"""Frozen DINO ViT-S/16 + expert-GT classification heads; Qwen is not used.

Train/evaluate on saved fish partitions. ViT tools also plug into the existing
quality/age/review workflow. Bad or unknown predicted quality skips age inference.
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from PIL import Image, ImageOps

from train_trout_feature_qwen import expert_rows, epoch_rows, validation_metrics, sha
from evaluate_trout_feature_qwen import predict_gated, final_prediction
from evaluate_trout_vlm import evaluation_rows, summarize
from train_trout_vlm import transform_image

MODEL = "facebook/dino-vits16"
REVISION = "abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd"
PROTOCOL = "dino_vits16_expert_gt_classifier_v1"


class ViTFeatures(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, pixels, highres=False):
        self.backbone.eval()
        return self.backbone(pixel_values=pixels, interpolate_pos_encoding=highres).last_hidden_state[:, 0].float()


def make_head(feature_dim, classes):
    return nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 128),
                         nn.GELU(), nn.Dropout(0.1), nn.Linear(128, classes))


def targets(frame, task):
    return torch.tensor(frame.age4.astype(int).tolist() if task == "age" else
                        frame.quality_gt.eq("bad").astype(int).tolist(), dtype=torch.long)


def validate_images(rows):
    if not rows.path.map(lambda p: Path(str(p)).is_file()).all():
        raise FileNotFoundError("Missing image paths; use the original HPC label table")


def inspect_vit_bundle(run, task, table, label_hash):
    cfg = json.loads((run / "training_config.json").read_text())
    if (cfg.get("protocol") != PROTOCOL or cfg.get("task") != task
            or cfg.get("model") != MODEL or cfg.get("revision") != REVISION
            or cfg.get("labels_sha256") != label_hash or cfg.get("feature_dim") != 384
            or cfg.get("qwen_used") is not False or cfg.get("encoder_frozen") is not True):
        raise ValueError("ViT bundle task/protocol/GT/model differs")
    train, val = expert_rows(table, task)
    expected = pd.concat([train, val])[["scale_id", "fish_key", "split"]].sort_values("scale_id").reset_index(drop=True)
    saved = pd.read_csv(run / "used_rows.csv")[["scale_id", "fish_key", "split"]].sort_values("scale_id").reset_index(drop=True)
    if not expected.equals(saved):
        raise ValueError("ViT bundle/current fish or image partitions differ")
    files = [run / "head.pt", run / "selection.json", run / "training_config.json",
             run / "encoder/config.json", run / "encoder/preprocessor_config.json"]
    weights = list((run / "encoder").glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError("Packaged ViT safetensors weights missing")
    files.extend(weights)
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    return cfg, {str(path.relative_to(run)): sha(path) for path in sorted(files)}


class VitTools:
    def __init__(self, runs, configs, device="cuda"):
        from transformers import ViTModel, AutoImageProcessor
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("An allocated CUDA GPU is required")
        self.device = device
        self.encoders, self.processors, self.heads = {}, {}, {}
        for task, run in runs.items():
            backbone = ViTModel.from_pretrained(run / "encoder", local_files_only=True,
                                               add_pooling_layer=False, attn_implementation="sdpa")
            if backbone.config.hidden_size != configs[task]["feature_dim"]:
                raise ValueError("Packaged ViT/head feature dimensions differ")
            self.encoders[task] = ViTFeatures(backbone).to(device).eval()
            self.processors[task] = AutoImageProcessor.from_pretrained(run / "encoder", local_files_only=True, use_fast=False)
            head = make_head(configs[task]["feature_dim"], 2 if task == "quality" else 4)
            head.load_state_dict(torch.load(run / "head.pt", map_location="cpu", weights_only=True), strict=True)
            self.heads[task] = head.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def scores(self, image, task, size=224):
        # Resize the whole scale, never center-crop annuli away.
        pixels = self.processors[task](images=image, size={"height": size, "width": size},
                                      return_tensors="pt")["pixel_values"].to(self.device)
        features = self.encoders[task](pixels, highres=size != 224)
        logits = self.heads[task](features).float()[0]
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite ViT logits")
        return logits.log_softmax(-1).cpu().tolist()

    def predict(self, image, task):
        scores = self.scores(image, task)
        pred = max(range(len(scores)), key=lambda i: scores[i])
        value = {"decision": "bad" if pred == 1 else "readable"} if task == "quality" else {"prediction": pred}
        return pred, json.dumps(value), None

    def inspect(self, image, task, view, policy):
        size = 224
        if view == "rotation":
            image = image.transpose(Image.Transpose.ROTATE_90)
        elif view == "contrast":
            image = transform_image(image, contrast=policy["contrast"])
        elif view == "full_frame_highres":
            size = policy["highres_size"]
        scores = self.scores(image, task, size)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        pred = ranked[0]
        return {"prediction": pred, "ranking_prediction": pred, "scores": scores,
                "margin": scores[pred] - scores[ranked[1]], "error": None,
                "raw": json.dumps({"decision": "bad" if pred == 1 else "readable"}
                                  if task == "quality" else {"prediction": pred}),
                "input_size": size, "outside_training_resolution": size != 224,
                "candidate_forward_calls": 0, "classifier_forward_calls": 1,
                "scoring": "classifier_log_softmax_gap_uncalibrated"}


def train(args, device="cuda"):
    table = pd.read_csv(args.labels)
    train_rows, val_rows = expert_rows(table, args.task)
    validate_images(pd.concat([train_rows, val_rows]))
    print(f"ViT task={args.task} train={len(train_rows)} validation={len(val_rows)}; test unused; Qwen absent", flush=True)
    print(train_rows.answer.value_counts().to_string(), flush=True)
    if args.dry_run:
        print("Dry run passed; no model downloaded, GPU used, or output written")
        return
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("An allocated CUDA GPU is required")
    from transformers import ViTModel, AutoImageProcessor, set_seed
    from tqdm.auto import tqdm
    set_seed(args.seed)
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
    if getattr(processor, "do_center_crop", False):
        raise ValueError("Refusing a processor that crops scale material")
    backbone = ViTModel.from_pretrained(MODEL, revision=REVISION,
                                       add_pooling_layer=False, attn_implementation="sdpa")
    encoder = ViTFeatures(backbone).to(device).eval()
    feature_dim = backbone.config.hidden_size
    if feature_dim != 384:
        raise ValueError("Unexpected DINO ViT-S feature dimension")

    def extract(frame):
        features = []
        for start in tqdm(range(0, len(frame), args.batch_size), desc="frozen ViT features"):
            images = []
            for path in frame.path.iloc[start:start + args.batch_size]:
                with Image.open(path) as image:
                    images.append(ImageOps.exif_transpose(image).convert("RGB"))
            pixels = processor(images=images, size={"height": 224, "width": 224},
                               return_tensors="pt")["pixel_values"].to(device)
            features.append(encoder(pixels).cpu())
        return torch.cat(features)

    # Only the frozen encoder sees validation images; no fitting on validation/test.
    train_features, val_features = extract(train_rows), extract(val_rows)
    head = make_head(feature_dim, 2 if args.task == "quality" else 4).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    labels = {"train": targets(train_rows, args.task), "validation": targets(val_rows, args.task)}
    criterion = nn.CrossEntropyLoss()
    args.out.mkdir(parents=True)
    backbone.save_pretrained(args.out / "encoder", safe_serialization=True)
    processor.save_pretrained(args.out / "encoder")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"protocol": PROTOCOL, "model": MODEL, "revision": REVISION,
        "labels_sha256": sha(args.labels), "feature_dim": feature_dim,
        "encoder_frozen": True, "qwen_used": False, "uses_length_weight": False,
        "supervision": "expert_GT_only", "image_size": 224, "crop": False,
        "feature": "final_CLS_token", "selection_metric": "validation_macro_f1",
        "trainable_parameters": sum(p.numel() for p in head.parameters()),
        "frozen_encoder_parameters": sum(p.numel() for p in encoder.parameters()),
        "train_class_counts": {key: int(value) for key, value in train_rows.answer.value_counts().items()}})
    (args.out / "training_config.json").write_text(json.dumps(config, indent=2))
    pd.concat([train_rows, val_rows]).to_csv(args.out / "used_rows.csv", index=False)
    positions = pd.Series(range(len(train_rows)), index=train_rows.scale_id)
    best_key, stale, history = (-float("inf"), -float("inf")), 0, []
    for epoch in range(args.epochs):
        sampled = epoch_rows(train_rows, args.seed + epoch, args.class_balanced)
        order = positions.loc[sampled.scale_id].to_numpy()
        head.train()
        total = 0
        for start in range(0, len(order), args.batch_size):
            idx = torch.as_tensor(order[start:start + args.batch_size], dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(train_features[idx].to(device)), labels["train"][idx].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite classification loss")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(idx)
        head.eval()
        predictions, val_total = [], 0
        with torch.no_grad():
            for start in range(0, len(val_rows), args.batch_size):
                features = val_features[start:start + args.batch_size].to(device)
                target = labels["validation"][start:start + args.batch_size].to(device)
                logits = head(features)
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Non-finite validation logits")
                val_total += criterion(logits, target).item() * len(target)
                predictions.extend(logits.argmax(-1).cpu().tolist())
        record = {"epoch": epoch + 1, "train_loss": total / len(train_rows),
                  "validation_loss": val_total / len(val_rows),
                  **validation_metrics(labels["validation"].tolist(), predictions, args.task)}
        history.append(record)
        print(json.dumps(record), flush=True)
        pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
        key = (record["validation_macro_f1"], -record["validation_loss"])
        if key > best_key:
            best_key, stale = key, 0
            torch.save({key: value.detach().cpu() for key, value in head.state_dict().items()}, args.out / "head.pt")
            (args.out / "selection.json").write_text(json.dumps(record, indent=2))
        else:
            stale += 1
        if stale >= args.patience:
            break
    print("Saved ViT classifier:", args.out)


def evaluate(args):
    table = pd.read_csv(args.labels)
    rows = evaluation_rows(table, args.split)
    if not rows.quality_source.isin(["expert_direct", "expert_quality_csv"]).all():
        raise ValueError("Evaluation quality must be direct expert GT")
    if args.split == "test" and not args.confirm_test:
        raise ValueError("Use validation first; explicit --confirm-test is required")
    if args.limit:
        rows = rows.sample(frac=1, random_state=100).head(args.limit).reset_index(drop=True)
    validate_images(rows)
    runs = {"quality": args.quality_run, "age": args.age_run}
    configs, hashes = {}, {}
    for task, folder in runs.items():
        configs[task], hashes[task] = inspect_vit_bundle(folder, task, table, sha(args.labels))
    if args.dry_run:
        print(f"Dry run passed: {len(rows)} rows, both ViT bundles checked, no model loaded")
        return
    tools = VitTools(runs, configs)
    args.out.mkdir(parents=True)
    (args.out / "evaluation_config.json").write_text(json.dumps({"protocol": PROTOCOL,
        "split": args.split, "limit": args.limit, "bundle_hashes": hashes,
        "labels_sha256": sha(args.labels), "qwen_used": False,
        "age_inference_policy": "predicted_readable_only_no_GT_override"}, indent=2))
    records = []
    for row in rows.to_dict("records"):
        with Image.open(row["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        quality, age, skipped = predict_gated(image, tools.predict)
        q, qraw, qerror = quality
        a, araw, aerror = age
        readable = row["quality_gt"] == "readable"
        record = {"model": "vit_dino_head", "scale_id": row["scale_id"], "fish_key": row["fish_key"],
            "quality_gt": row["quality_gt"], "age_gt": int(row["age4"]) if readable else -1,
            "quality_prediction": q, "age_prediction": a, "quality_raw": qraw, "age_raw": araw,
            "quality_error": qerror, "age_error": aerror, "age_skipped": skipped,
            "pipeline_gt": int(row["age4"]) if readable else 4, "pipeline_prediction": final_prediction(q, a),
            "image_sha256": sha(row["path"])}
        records.append(record)
        with (args.out / "predictions.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"{row['scale_id']}: gate={q} age={'skipped' if skipped else a} final={record['pipeline_prediction']}", flush=True)
    summarize(records, args.out, age_gated=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--task", choices=["quality", "age"], required=True)
    training.add_argument("--epochs", type=int, default=30)
    training.add_argument("--patience", type=int, default=5)
    training.add_argument("--batch-size", type=int, default=32)
    training.add_argument("--lr", type=float, default=1e-3)
    training.add_argument("--seed", type=int, default=100)
    training.add_argument("--class-balanced", action="store_true")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--quality-run", type=Path, required=True)
    evaluation.add_argument("--age-run", type=Path, required=True)
    evaluation.add_argument("--split", choices=["validation", "test"], default="validation")
    evaluation.add_argument("--confirm-test", action="store_true")
    evaluation.add_argument("--limit", type=int, default=0)
    for command in [training, evaluation]:
        command.add_argument("--labels", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a new output directory; existing experiments are preserved")
    if args.command == "train":
        if min(args.epochs, args.patience, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
            raise ValueError("Invalid training parameters")
        train(args)
    else:
        if args.limit < 0:
            raise ValueError("Limit cannot be negative")
        evaluate(args)


if __name__ == "__main__":
    main()
