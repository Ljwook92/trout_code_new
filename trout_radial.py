"""Frozen DINO + radial spacing features for the integrated Trout labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch import nn

MODEL = "facebook/dino-vits16"
REVISION = "abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd"
AGES = ["0+", "1+", "2+", "3+", "4+"]
QUALITY = ["readable", "bad"]
BINS, RAYS = 8, 48
ROOT = Path("/cluster/pixstor/hdtg3-lab/jlc3q/Trout")


def table(root, csv):
    df = pd.read_csv(csv)
    for key in ("image_id", "relative_path", "pixel_sha256", "fish_key"):
        if df[key].isna().any() or (key != "fish_key" and not df[key].is_unique):
            raise ValueError("Missing or duplicate key: " + key)
    if not df.status.eq("included").all() or not df.quality.isin(QUALITY).all():
        raise ValueError("Use GT/labeled.csv only")
    read = df.quality.eq("readable")
    if not df.age.isna().equals(~read) or not df.age[read].isin(range(7)).all():
        raise ValueError("Invalid age/quality combination")
    if df.groupby("fish_key").age.nunique().max() > 1:
        raise ValueError("Conflicting ages within fish")
    df["target"] = df.age.fillna(5).clip(upper=4).astype(int)
    df.loc[~read, "target"] = 5
    df["path"] = [root / p for p in df.relative_path]
    for p in df.path:
        if not p.resolve().is_relative_to(root.resolve()) or not p.is_file():
            raise FileNotFoundError(p)
    return df


def holdout(df, fraction, seed):
    # Select a class-balanced group partition without consulting model predictions.
    counts = np.bincount(df.target, minlength=6)
    if not counts.all():
        raise ValueError("Each class must be represented")
    best, score = None, np.inf
    for _, idx in GroupShuffleSplit(300, test_size=fraction, random_state=seed).split(
        df, groups=df.fish_key
    ):
        n = np.bincount(df.target.iloc[idx], minlength=6)
        err = np.mean((n / counts - fraction) ** 2)
        if (n > 0).all() and (n < counts).all() and err < score:
            best, score = df.index[idx], err
    if best is None:
        raise ValueError("Cannot split with all classes present")
    return best


def partition(df, seed):
    df = df.copy()
    df["split"] = "train"
    df.loc[holdout(df, 0.2, seed), "split"] = "test"
    df.loc[holdout(df[df.split == "train"], 0.2, seed + 1), "split"] = "validation"
    return df


def center(gray):
    # Circular edge normals intersect at the focus. Fit their intersection
    # robustly, falling back to frame center on flat or degenerate inputs.
    h, w = gray.shape
    mid = np.array([(w - 1) / 2, (h - 1) / 2])
    gy, gx = np.gradient(gaussian_filter(gray, 1.2))
    mag = np.hypot(gx, gy)
    y, x = np.where(mag > max(0.003, np.percentile(mag, 85)))
    if len(x) < 100:
        return mid, False
    normals = np.stack([-gy[y, x], gx[y, x]], axis=1) / mag[y, x, None]
    rhs = (normals * np.stack([x, y], axis=1)).sum(1)
    c = mid
    for _ in range(5):
        weight = 1 / (1 + ((normals @ c - rhs) / (0.15 * min(h, w))) ** 2)
        mat = normals.T @ (weight[:, None] * normals)
        if np.linalg.cond(mat) > 100:
            return mid, False
        c = np.linalg.solve(mat, normals.T @ (weight * rhs))
    if np.any(abs(c - mid) > 0.85 * mid):
        return mid, False
    return c, True


def radial(image, preview=None):
    small = image.convert("L")
    small.thumbnail((512, 512))
    c, ok = center(np.asarray(small, dtype=np.float32) / 255)
    c *= np.array(image.size) / small.size
    angle = np.arange(RAYS) * (2 * np.pi / RAYS)
    direction = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    edge = np.where(direction > 0, np.array(image.size) - 1 - c, c)
    lengths = (edge / np.maximum(abs(direction), 1e-8)).min(1)
    r = np.arange(int(lengths.max()) + 1)
    xy = c + direction[:, None, :] * r[None, :, None]
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255
    signals = map_coordinates(gray, xy[:, :, ::-1].transpose(2, 0, 1), order=1, mode="nearest")
    # Dark growth-line candidates, not validated annual rings.
    signals = gaussian_filter1d(signals, 10, axis=1) - gaussian_filter1d(signals, 1, axis=1)
    gaps = [[] for _ in range(BINS)]
    hits = np.zeros((BINS, RAYS))
    if preview:
        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)
    for i, length in enumerate(lengths):
        s = signals[i, : int(length)]
        peaks = (
            find_peaks(s, distance=3, prominence=max(0.015, float(s.std()) * 0.65))[0]
            if len(s) > 5
            else []
        )
        if preview and i % 4 == 0:
            draw.line([tuple(c), tuple(c + direction[i] * length)], fill="cyan", width=2)
            for p in peaks:
                x, y = xy[i, p]
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="yellow")
        for p, q in zip(peaks, peaks[1:]):
            k = int((p + q) * 0.5 * BINS / length)
            gaps[k].append((q - p) / length)
            hits[k, i] += 1
    if preview:
        x, y = c
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill="red")
        overlay.thumbnail((1200, 1200))
        overlay.save(preview)
    stats = []
    for k, g in enumerate(gaps):
        stats.extend(
            [np.mean(hits[k] > 0), hits[k].mean(), *np.quantile(g or [0], [0.25, 0.5, 0.75])]
        )
    return c, np.array([float(ok), *stats], dtype=np.float32)


def pool(tokens, centers):
    # Distance as a fraction of the ray to the frame edge (not scale edge).
    patches = tokens[:, 1:]
    side = int(patches.shape[1] ** 0.5)
    grid = (torch.arange(side, device=tokens.device) + 0.5) / side
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    delta = torch.stack([x.flatten(), y.flatten()], 1) - centers[:, None, :]
    edge = torch.where(delta > 0, 1 - centers[:, None, :], centers[:, None, :])
    radius = (delta.abs() / edge.clamp_min(1e-6)).amax(2)
    band = (radius * BINS).long().clamp(0, BINS - 1)
    mask = nn.functional.one_hot(band, BINS).float().transpose(1, 2)
    pooled = (mask @ patches) / mask.sum(2, keepdim=True).clamp_min(1)
    return torch.cat([tokens[:, 0], pooled.flatten(1)], 1)


@torch.no_grad()
def extract(df, batch, size, device, preview_dir):
    from transformers import ViTModel, AutoImageProcessor
    from tqdm import trange

    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
    if getattr(processor, "do_center_crop", False):
        raise ValueError("Unexpected center crop")
    model = (
        ViTModel.from_pretrained(
            MODEL, revision=REVISION, add_pooling_layer=False, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    results = []
    for start in trange(0, len(df), batch, desc="DINO + radial"):
        images, centers, stats = [], [], []
        for index, row in df.iloc[start : start + batch].iterrows():
            with Image.open(row.path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            preview = None
            if preview_dir and row.split == "train":
                name = preview_dir / f"{row.target}_{row.river}.jpg"
                if not name.exists():
                    preview = name
            c, values = radial(image, preview)
            images.append(image)
            centers.append(c / image.size)
            stats.append(values)
        pixels = processor(
            images=images, size={"height": size, "width": size}, return_tensors="pt"
        ).pixel_values
        tokens = model(
            pixel_values=pixels.to(device), interpolate_pos_encoding=True
        ).last_hidden_state.float()
        visual = pool(tokens, torch.tensor(np.array(centers), dtype=torch.float32, device=device))
        results.append(torch.cat([visual.cpu(), torch.from_numpy(np.stack(stats))], 1))
    features = torch.cat(results)
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite descriptors")
    return features


class Fusion(nn.Module):
    def __init__(self, dim, classes):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(dim - 41, 128), nn.LayerNorm(128), nn.GELU())
        self.spacing = nn.Sequential(nn.Linear(41, 32), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(160, classes))

    def forward(self, x):
        return self.head(torch.cat([self.visual(x[:, :-41]), self.spacing(x[:, -41:])], 1))


def fit(x, df, task, epochs, device, out, head_factory=Fusion):
    quality = task == "quality"
    n = 2 if quality else 5
    y = torch.tensor((df.target == 5).astype(int).values if quality else df.target.values)
    eligible = y < n
    train = eligible & torch.tensor(df.split.eq("train").values)
    val = eligible & torch.tensor(df.split.eq("validation").values)
    mean = x[train].mean(0)
    std = x[train].std(0).clamp_min(1e-5)
    z = ((x - mean) / std).clamp(-6, 6).to(device)
    net = head_factory(x.shape[1], n).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.01)
    weight = torch.bincount(y[train]).float().rsqrt().to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    ids = torch.where(train)[0]
    truth = y.to(device)
    best, history = -1, []
    for epoch in range(1, epochs + 1):
        net.train()
        for idx in ids[torch.randperm(len(ids))].split(64):
            opt.zero_grad()
            loss = criterion(net(z[idx]), truth[idx])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(z[val]).argmax(1).cpu()
        score = f1_score(y[val].numpy(), pred.numpy(), average="macro", zero_division=0)
        print(f"{task} epoch={epoch} validation_macro_f1={score:.4f}", flush=True)
        history.append((epoch, score))
        if score > best:
            best, chosen = score, epoch
            torch.save(
                dict(mean=mean, std=std, state=net.state_dict(), epoch=epoch), out / f"{task}.pt"
            )
        elif epoch - chosen >= 6:
            break
    pd.DataFrame(history, columns=["epoch", "validation_macro_f1"]).to_csv(
        out / f"{task}_history.csv", index=False
    )


def load_head(out, task, head_factory=Fusion):
    data = torch.load(out / f"{task}.pt", map_location="cpu", weights_only=True)
    net = head_factory(len(data["mean"]), 2 if task == "quality" else 5)
    net.load_state_dict(data["state"])
    net.eval()

    def predict(x):
        return net(((x - data["mean"]) / data["std"]).clamp(-6, 6)).argmax(1)

    return predict


@torch.no_grad()
def gated(x, quality, age):
    gate = quality(x)
    result = torch.full_like(gate, 5)
    passed = gate == 0
    if passed.any():
        result[passed] = age(x[passed])
    return result.numpy()


def evaluate(x, df, out, split):
    pred = gated(x, load_head(out, "quality"), load_head(out, "age"))
    report_predictions(df, pred, out, split)


def report_predictions(df, pred, out, split):
    gt = df.target.to_numpy()
    rows = df[["image_id", "fish_key", "river", "class", "target"]].copy()
    rows["quality_pred"] = np.where(pred == 5, "bad", "readable")
    rows["age_pred"] = [AGES[p] if p != 5 else None for p in pred]
    rows["final_pred"] = [(AGES + ["bad"])[p] for p in pred]
    rows.to_csv(out / f"{split}_predictions.csv", index=False)
    accepted = (gt != 5) & (pred != 5)
    for key, a, b, names in [
        ("quality", (gt == 5).astype(int), (pred == 5).astype(int), QUALITY),
        ("age_passed", gt[accepted], pred[accepted], AGES),
        ("pipeline", gt, pred, AGES + ["bad"]),
    ]:
        ids = list(range(len(names)))
        cm = confusion_matrix(a, b, labels=ids) if len(a) else np.zeros((len(ids), len(ids)), int)
        pd.DataFrame(cm, index=names, columns=names).to_csv(out / f"{split}_{key}_confusion.csv")
        report = (
            classification_report(a, b, labels=ids, target_names=names, digits=4, zero_division=0)
            if len(a)
            else "No accepted readable images"
        )
        print(key, report, sep="\n")
        (out / f"{split}_{key}.txt").write_text(report)
    metrics = dict(
        support=len(gt),
        pipeline_accuracy=float((gt == pred).mean()),
        readable_age_coverage=float(accepted.sum() / (gt != 5).sum()),
        readable_age_accuracy_including_rejections=float((gt == pred)[gt != 5].mean()),
        bad_pass_rate=float((pred[gt == 5] != 5).mean()),
    )
    print(metrics)
    (out / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["check", "train", "test"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "model_outputs/vit_radial_v1")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--size", type=int, choices=[224, 384, 448], default=448)
    args = p.parse_args()
    if min(args.batch_size, args.epochs) < 1:
        p.error("batch size and epochs must be positive")
    out = args.out
    csv = args.root / "GT/labeled.csv"
    df = table(args.root, csv)
    config = dict(
        gt=hashlib.sha256(csv.read_bytes()).hexdigest(),
        model=MODEL,
        revision=REVISION,
        protocol=1,
        ages=AGES,
        seed=args.seed,
        size=args.size,
        epochs=args.epochs,
    )
    if args.mode == "test":
        saved = json.loads((out / "config.json").read_text())
        for key in ("gt", "model", "revision", "protocol", "ages"):
            if config[key] != saved[key]:
                raise ValueError("Changed run: " + key)
        args.size = saved["size"]
        manifest = (out / "split.csv").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != saved["split_hash"]:
            raise ValueError("Split changed")
        df = df.merge(
            pd.read_csv(out / "split.csv")[["image_id", "split"]],
            on="image_id",
            validate="one_to_one",
        )
    else:
        df = partition(df, args.seed)
    print(
        pd.crosstab(df.split, df.target),
        df.groupby("split").fish_key.nunique(),
        sep="\n",
        flush=True,
    )
    if args.mode == "check":
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Use an allocated CUDA node")
    torch.manual_seed(args.seed)
    if args.mode == "train":
        out.mkdir(parents=True, exist_ok=False)
        (out / "previews").mkdir()
        df[["image_id", "fish_key", "river", "target", "split"]].to_csv(
            out / "split.csv", index=False
        )
        config["split_hash"] = hashlib.sha256((out / "split.csv").read_bytes()).hexdigest()
        (out / "config.json").write_text(json.dumps(config, indent=2))
        dev = df[df.split != "test"].reset_index(drop=True)
        x = extract(dev, args.batch_size, args.size, "cuda", out / "previews")
        for task in ("quality", "age"):
            fit(x, dev, task, args.epochs, "cuda", out)
        val = dev.split.eq("validation").values
        evaluate(x[val], dev[val], out, "validation")
    else:
        if not (out / "validation_metrics.json").is_file():
            raise ValueError("Training incomplete")
        test = df[df.split == "test"]
        evaluate(extract(test, args.batch_size, args.size, "cuda", None), test, out, "test")


if __name__ == "__main__":
    main()
