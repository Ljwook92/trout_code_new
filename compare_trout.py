"""Compare four age heads with the original V1 split and quality checkpoint."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score
from tqdm import tqdm

import trout_radial as v1

MODELS = ("V1_vit_radial", "V2_simclr", "V3_simclr_vit", "V4_simclr_vit_radial")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohort(df, master, manifest, root):
    keys = ["image_id", "fish_key", "river", "target"]
    if len(df) != len(manifest):
        raise ValueError("Unexpected V1 manifest size")
    df = df.merge(manifest[keys + ["split"]], on=keys, how="left", validate="one_to_one")
    if (
        df.split.isna().any()
        or set(df.split) != {"train", "validation", "test"}
        or df.groupby("fish_key").split.nunique().max() != 1
    ):
        raise ValueError("Missing, inconsistent or overlapping V1 split")
    for key in ("image_id", "fish_key", "relative_path", "pixel_sha256"):
        if master[key].isna().any() or (key != "fish_key" and not master[key].is_unique):
            raise ValueError("Invalid master key: " + key)
    if (
        not master.status.eq("included").all()
        or not master.quality.isin(["readable", "bad", "unknown"]).all()
    ):
        raise ValueError("Excluded entry in master")
    known = master[master.quality != "unknown"]
    cols = ["image_id", "fish_key", "relative_path", "pixel_sha256", "class", "quality"]
    if set(known[cols].itertuples(index=False, name=None)) != set(
        df[cols].itertuples(index=False, name=None)
    ):
        raise ValueError("Master/labeled identity mismatch")
    held = set(df.loc[df.split != "train", "fish_key"])
    unknown = master[master.quality.eq("unknown") & ~master.fish_key.isin(held)].copy()
    unknown["path"] = [root / p for p in unknown.relative_path]
    root = root.resolve()
    for p in unknown.path:
        if not p.resolve().is_relative_to(root) or not p.is_file():
            raise FileNotFoundError(p)
    train = df[df.split.eq("train") & df.quality.eq("readable")]
    ssl = pd.concat([train, unknown], ignore_index=True)
    if set(ssl.fish_key) & held or not ssl.pixel_sha256.is_unique:
        raise ValueError("SSL leakage")
    return df, ssl


def inputs(root, run):
    gt = root / "GT"
    cfg = json.loads((run / "config.json").read_text())
    if (cfg["model"], cfg["revision"], cfg["ages"], cfg["protocol"]) != (
        v1.MODEL,
        v1.REVISION,
        v1.AGES,
        1,
    ):
        raise ValueError("Unexpected V1 config")
    if cfg["gt"] != sha(gt / "labeled.csv") or cfg["split_hash"] != sha(run / "split.csv"):
        raise ValueError("V1 labels or split changed")
    df, ssl = cohort(
        v1.table(root, gt / "labeled.csv"),
        pd.read_csv(gt / "integrated_master.csv"),
        pd.read_csv(run / "split.csv"),
        root,
    )
    print(pd.crosstab(df.split, df.target), ssl.quality.value_counts(), sep="\n", flush=True)
    hashes = {
        p: sha(run / p)
        for p in ["config.json", "quality.pt", "age.pt", "validation_predictions.csv"]
    }
    hashes["master"] = sha(gt / "integrated_master.csv")
    return df, ssl, cfg, hashes


class Scales(Dataset):
    def __init__(self, df, pairs):
        from torchvision import transforms as T

        self.files = df.path.tolist()
        self.pairs = pairs
        self.resize = T.Resize((224, 224), antialias=True)
        self.transform = T.Compose(
            (
                [
                    T.RandomHorizontalFlip(),
                    T.RandomVerticalFlip(),
                    T.RandomChoice(
                        [T.RandomRotation((angle, angle)) for angle in (0, 90, 180, 270)]
                    ),
                    T.ColorJitter(contrast=0.25),
                ]
                if pairs
                else []
            )
            + [T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as raw:
            im = self.resize(ImageOps.exif_transpose(raw).convert("RGB"))
        x = self.transform(im)
        return (x, self.transform(im)) if self.pairs else x


def loader(df, args, pairs):
    return DataLoader(
        Scales(df, pairs),
        batch_size=args.ssl_batch,
        shuffle=pairs,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=torch.cuda.is_available(),
        drop_last=pairs and len(df) % args.ssl_batch == 1,
    )


def encoder(pretrained):
    from torchvision.models import resnet18, ResNet18_Weights

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Identity()
    return model


def ntxent(z, temp=0.2):
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temp
    n = len(z)
    sim.fill_diagonal_(float("-inf"))
    return F.cross_entropy(sim, (torch.arange(n, device=z.device) + n // 2) % n)


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def pretrain(df, args, out, device, pretrained=True):
    path = out / "ssl.pt"
    model = encoder(pretrained and not path.exists()).to(device)
    proj = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 128)).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(proj.parameters()), lr=3e-4)
    history = []
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["encoder"])
        proj.load_state_dict(saved["projection"])
        opt.load_state_dict(saved["optimizer"])
        history = saved["history"]
    batches = loader(df, args, True)
    for epoch in range(len(history), args.ssl_epochs):
        torch.manual_seed(args.seed + epoch)
        losses = []
        for a, b in tqdm(batches, desc=f"SimCLR {epoch+1}/{args.ssl_epochs}"):
            opt.zero_grad(set_to_none=True)
            loss = ntxent(proj(model(torch.cat([a, b]).to(device))))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite contrastive loss")
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        print("SimCLR", epoch + 1, history[-1], flush=True)
        atomic_save(
            dict(
                encoder=model.state_dict(),
                projection=proj.state_dict(),
                optimizer=opt.state_dict(),
                history=history,
            ),
            path,
        )
    pd.DataFrame({"loss": history}).to_csv(out / "ssl_history.csv", index=False)
    return model.eval()


@torch.no_grad()
def descriptors(df, args, cfg, model, device):
    cnn = torch.cat(
        [model(x.to(device)).cpu() for x in tqdm(loader(df, args, False), desc="ResNet18")]
    )
    vit = v1.extract(df, args.batch_size, cfg["size"], device, None)
    if not torch.isfinite(cnn).all() or vit.shape != (len(df), 3497):
        raise ValueError("Invalid feature matrix")
    return cnn, vit


def features(cnn, vit):
    # V3 has no radial inputs in its age head. All gates still use V1.
    return [vit, cnn, torch.cat([cnn, vit[:, :384]], 1), torch.cat([cnn, vit], 1)]


def head(dim, classes):
    if dim == 4009:
        return v1.Fusion(dim, classes)
    return nn.Sequential(
        nn.Linear(dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, classes)
    )


def scores(gt, pred):
    ok = (gt < 5) & (pred < 5)
    result = {
        "images": len(gt),
        "pipeline_accuracy": float(np.mean(gt == pred)),
        "pipeline_macro_f1": f1_score(gt, pred, labels=range(6), average="macro", zero_division=0),
        "age_passed_n": int(ok.sum()),
    }
    if ok.any():
        result.update(
            age_accuracy=float(np.mean(gt[ok] == pred[ok])),
            age_macro_f1=f1_score(
                gt[ok], pred[ok], labels=range(5), average="macro", zero_division=0
            ),
        )
    for i in [2, 3]:
        result[f"recall_{i}_gated"] = (
            float(np.mean(pred[gt == i] == i)) if (gt == i).any() else None
        )
    return result


def compare(df, matrices, base, out, split):
    quality = v1.load_head(base, "quality")
    gate = quality(matrices[0])
    gt = df.target.to_numpy()
    paired = df[["image_id", "fish_key", "river", "source", "target"]].copy()
    summary, rivers, fish = [], [], []
    for i, (name, x) in enumerate(zip(MODELS, matrices)):
        folder = out / name
        age = v1.load_head(folder if i else base, "age", head if i else v1.Fusion)
        pred = v1.gated(x, lambda _: gate, age)
        if not i and split == "validation":
            ref = pd.read_csv(base / "validation_predictions.csv").set_index(
                "image_id", verify_integrity=True
            )
            expected = ref.loc[df.image_id, "final_pred"].tolist()
            if expected != [(v1.AGES + ["bad"])[k] for k in pred]:
                raise ValueError(
                    "V1 validation replay differs. Check V1 data, weights and batch size."
                )
        print(name, flush=True)
        v1.report_predictions(df, pred, folder, split)
        paired[name] = pred
        per_fish = (
            df.assign(correct=gt == pred)
            .groupby(["river", "fish_key", "target"], as_index=False)
            .agg(images=("correct", "size"), correct=("correct", "sum"))
        )
        per_fish["accuracy"] = per_fish.correct / per_fish.images
        per_fish["model"] = name
        fish.append(per_fish)
        summary.append(
            dict(
                model=name,
                **scores(gt, pred),
                mean_fish_age_accuracy=per_fish.loc[per_fish.target < 5, "accuracy"].mean(),
            )
        )
        for river in sorted(df.river.unique()):
            idx = df.river.to_numpy() == river
            rivers.append(dict(model=name, river=river, **scores(gt[idx], pred[idx])))
    paired.to_csv(out / f"{split}_paired.csv", index=False)
    pd.concat(fish).to_csv(out / f"{split}_fish.csv", index=False)
    pd.DataFrame(rivers).to_csv(out / f"{split}_rivers.csv", index=False)
    frame = pd.DataFrame(summary)
    frame.to_csv(out / f"{split}_comparison.csv", index=False)
    print(frame.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "train", "test"])
    parser.add_argument("--root", type=Path, default=v1.ROOT)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ssl-epochs", type=int, default=10)
    parser.add_argument("--ssl-batch", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.ssl_epochs < 1 or args.ssl_batch < 2 or args.batch_size < 1 or args.workers < 0:
        parser.error("Invalid epochs/batch size/workers")
    base = args.baseline or args.root / "model_outputs/vit_radial_v1"
    out = args.out or args.root / "model_outputs/age_compare_v1"
    df, ssl, cfg, hashes = inputs(args.root, base)
    args.seed = cfg["seed"]
    print("SSL images:", len(ssl), "held-out fish overlap: 0", flush=True)
    if args.mode == "check":
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Use an allocated GPU")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    protocol = dict(
        protocol=1,
        inputs=hashes,
        ssl_epochs=args.ssl_epochs,
        ssl_batch=args.ssl_batch,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    config = out / "run.json"
    done = out / "finished.json"
    if args.mode == "test" or args.resume:
        saved = json.loads(config.read_text())
        if saved["inputs"] != hashes or saved["protocol"] != 1:
            raise ValueError("Changed inputs")
        if args.mode == "train" and saved != protocol:
            raise ValueError("Use the same training flags to resume")
    if args.mode == "test":
        files = json.loads(done.read_text())
        if any(sha(out / k) != v for k, v in files.items()):
            raise ValueError("Training artifacts changed")
        if (out / "test_comparison.csv").exists():
            raise FileExistsError("Test results already exist")
        test = df[df.split == "test"].reset_index(drop=True)
        model = encoder(False)
        model.load_state_dict(
            torch.load(out / "ssl.pt", map_location="cpu", weights_only=True)["encoder"]
        )
        compare(
            test,
            features(*descriptors(test, args, cfg, model.to(device).eval(), device)),
            base,
            out,
            "test",
        )
        return

    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
        ssl[["image_id", "fish_key", "quality"]].to_csv(out / "ssl_manifest.csv", index=False)
        config.write_text(json.dumps(protocol, indent=2))
    if done.exists():
        raise FileExistsError("Training complete. Use a different --out.")
    dev = df[df.split != "test"].reset_index(drop=True)
    val = dev.split.eq("validation").to_numpy()
    cache = out / "dev_features.pt"
    if cache.exists():
        cached = torch.load(cache, map_location="cpu", weights_only=True)
        if cached["encoder"] != sha(out / "ssl.pt") or cached["ids"] != dev.image_id.tolist():
            raise ValueError("Feature cache mismatch")
        cnn, vit = cached["cnn"], cached["vit"]
    else:
        model = pretrain(ssl, args, out, device)
        cnn, vit = descriptors(dev, args, cfg, model, device)
        atomic_save(
            dict(cnn=cnn, vit=vit, encoder=sha(out / "ssl.pt"), ids=dev.image_id.tolist()), cache
        )
    matrices = features(cnn, vit)
    for i, name in enumerate(MODELS):
        folder = out / name
        folder.mkdir(exist_ok=True)
        if i:
            torch.manual_seed(args.seed)
            v1.fit(matrices[i], dev, "age", cfg["epochs"], device, folder, head)
    compare(dev[val], [x[val] for x in matrices], base, out, "validation")
    files = ["run.json", "ssl.pt"] + [name + "/age.pt" for name in MODELS[1:]]
    done.write_text(json.dumps({f: sha(out / f) for f in files}, indent=2))


if __name__ == "__main__":
    main()
