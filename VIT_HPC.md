# Qwen-Free DINO ViT-S/16 Classifiers

## Why Qwen Is Optional

The current feature-Qwen adapters generate a class JSON from numerical image
features. For two-class usability and four-class age classification, a trained
classifier head can do this without a language model. A language model is NOT
required for the existing bounded review controller, rotations, contrast probes,
referral queues or human-GT retraining. Current feature-Qwen models and outputs
are preserved; this adds an alternative backend, not a claim that it is better.

This version is **image -> frozen DINO ViT-S/16 -> small MLP head**. It is NOT
ViT -> Qwen, not SimCLR-trained ViT, and not end-to-end ViT fine-tuning. It uses
the final CLS feature (384 dimensions) and directly predicts expert GT classes.
Quality and age heads are trained separately. No length/weight/filenames enter
the model. Quality bad=1 stops age inference; final pipeline bad=4 is not age 4.

Source: [DINO ViT-S/16 model card](https://huggingface.co/facebook/dino-vits16).
ImageNet-1k self-supervised DINO weights are pinned to revision
`abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd`. This is external pretraining, NOT
pretraining on our trout collection. The backbone stays frozen; only the small
head learns from direct expert labels. Existing fish partitions are reused.

## Setup and Training

Use an allocated GPU and the same torch/torchvision/Transformers environment as
the existing runs (`requirements-agent.txt`); PEFT and Qwen downloads are not
needed for this backend. Do not replace the HPC CUDA torch installation.

```bash
cd /home/jlc3q/data/Trout/trout_code_new
git pull --ff-only
export HF_HOME="/local/scratch/$USER/trout_hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_DISABLE_XET=1
mkdir -p "$HF_HUB_CACHE"

python trout_vit.py train \
  --labels agent_outputs/supervised_labels_v1.csv \
  --task quality --class-balanced \
  --out agent_outputs/vit_quality_v1 --dry-run
```

Dry run checks GT classes, fish partitions and image paths without downloading a
model. After it passes, train both heads:

```bash
python trout_vit.py train \
  --labels agent_outputs/supervised_labels_v1.csv \
  --task quality --class-balanced --out agent_outputs/vit_quality_v1

python trout_vit.py train \
  --labels agent_outputs/supervised_labels_v1.csv \
  --task age --class-balanced --out agent_outputs/vit_age_v1
```

Default head-only training: batch 32, at most 30 epochs, learning rate 1e-3,
validation macro-F1 selection, patience 5, seed 100. These are starting settings,
not tuned optimum values. Train images may be sampled repeatedly to balance
classes; no new GT/fish are invented. Validation is never resampled or augmented.
The frozen encoder's features are extracted once into RAM per split, not refitted
on validation. Test images are never loaded by training.

The official saved image processor resizes the entire frame to 224x224 and
normalizes it; center cropping is refused. There is no augmentation in this first
baseline. This isolates a simple, frozen ViT feature route, not the isolated
causal effect of removing Qwen: the encoder and training method also differ from
SimCLR-ResNet18/Qwen, so any gain cannot be attributed to Qwen alone.

Each output includes packaged `encoder/` (safetensors/config/processor), best
`head.pt`, `training_config.json`, `selection.json`, `history.csv`, and
`used_rows.csv`. Config records the fixed model revision, label checksum, training
class counts and trainable/frozen parameter counts. Inference uses local packaged
weights only; it does not download or load Qwen.

## Gated Evaluation Including GT-Bad

```bash
python trout_vit.py evaluate \
  --labels agent_outputs/supervised_labels_v1.csv \
  --quality-run agent_outputs/vit_quality_v1 \
  --age-run agent_outputs/vit_age_v1 \
  --split validation --out agent_outputs/vit_validation_v1
```

Only predicted readable invokes the age head, with no GT override. GT-bad stays
in quality and final five-class pipeline evaluation. `comparison.csv` reports
quality, all-GT-readable gated age (gate skips count as wrong), gate-passed
GT-readable age (conditional; read with coverage), and the final pipeline.
Reports/confusions use prefix `vit_dino_head_`; e.g.
`vit_dino_head_quality_report.txt`, `vit_dino_head_pipeline_report.txt`, and
`vit_dino_head_coverage.json`. Predictions preserve `age_skipped=true` for bad.
`--dry-run` and exploratory `--limit 20` are available. Test requires explicit
`--split test --confirm-test`, but the already-seen project test cannot become
a fresh independent final test for this new experiment. Use validation first.

## Existing Quality / Age / Review Agents

```bash
python trout_feature_agents.py run \
  --backend vit \
  --labels agent_outputs/supervised_labels_v1.csv \
  --quality-run agent_outputs/vit_quality_v1 \
  --age-run agent_outputs/vit_age_v1 \
  --split validation --limit 20 \
  --out agent_outputs/vit_agents_validation_pilot_v1
```

This reuses the SAME bounded quality/age/review/referral controller and expert
HTML/annotation/feedback workflow. No language model is involved. It compares
original, rotation and contrast predictions, then accepts or refers. Optional
`--highres-size 448` interpolates ViT position embeddings on the full frame and
is recorded as outside training resolution; do not assume it improves accuracy.

ViT review scores use classifier log-softmax gaps, not Qwen response-token gaps.
They remain uncalibrated; the same numerical margin does not imply the same
confidence or referral rate. Choose a new policy on validation. Policies include
backend, hashes and source-code fingerprints. Existing Qwen frozen-policy files
must not be silently reused for ViT or a changed workflow version. Default backend
remains `feature_qwen`, so old model paths are not replaced or reinterpreted.

Actual expert feedback may be imported with existing `apply-feedback`; retrain
with `trout_vit.py train --labels NEW_TABLE --out NEW_RUN` and validate before
switching run paths. No generated pseudo-labels or automatic model promotion.
