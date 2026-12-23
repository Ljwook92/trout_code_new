# Four age models on the integrated trout split

Run on the allocated GPU node with the same environment as trout_radial.py,
plus matching torchvision. Keep the original vit_radial_v1 run (config.json,
split.csv, quality.pt, age.pt and validation_predictions.csv). The two integrated
CSVs must be under GT/ and the images under the dataset root.

```bash
cd /home/jlc3q/data/Trout/trout_code_new
git pull --ff-only
export HF_HOME="/local/scratch/$USER/trout_hf"
export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_DISABLE_XET=1
export TORCH_HOME="/local/scratch/$USER/trout_torch"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HF_HUB_CACHE" "$TORCH_HOME"
python compare_trout.py check
python -u compare_trout.py train
```

Default root: /cluster/pixstor/hdtg3-lab/jlc3q/Trout. Change --root,
--baseline or --out if needed. Output: model_outputs/age_compare_v1 under root.
No changes to V1. Use train --resume with the same flags after interruption:
checkpoint at each completed SSL epoch, then cache combined development features.
Head fits restart. Worker augmentations may differ on resume. Use a new output
directory for changed settings. Default --workers 2; use 0 if multiprocessing
fails. --ssl-batch 128 controls ResNet, --batch-size 32 controls DINO.
Check validates input metadata and paths, not actual pixel bytes or GPU memory.

- V1: saved DINO CLS, radial patch pools and spacing classifier.
- V2: ImageNet ResNet18 adapted by SimCLR (512 features).
- V3: V2 plus frozen DINO CLS (896).
- V4: V3 plus 8 DINO band pools and 41 radial features (4009).
- Every arm uses the same V1 quality gate. A rejected image never enters the
  inference age head. Shared input features are computed before gating.
  As in V1, select age checkpoints using all GT-readable validation images.
  The V1 validation replay must reproduce the original final predictions.
- NT-Xent, temperature 0.2, Adam 0.0003, 10 epochs by default; two 224px
  whole-frame views with flips, right-angle rotations, contrast. Only readable
  training images plus unknown images outside validation/test fish. No pseudo
  ages; unknown images may include damaged scales. Different scales from the
  same fish may be in-batch negatives. No attempt to resolve aliases across IDs.
- Select using validation_comparison.csv. Age accuracy/F1 are conditional on
  GT-readable gate passes. Gated recalls count rejections as missed. Pipeline
  includes Bad. mean_fish_age_accuracy averages each fish's readable-image
  correctness including rejections, not a vote. Also see validation_fish.csv,
  validation_rivers.csv and validation_paired.csv (target/prediction 0..3,
  4 = four or older, 5 = Bad). Per-arm directories have reports and confusion
  matrices (true rows, predicted columns). V3 vs V4 measures the combined
  effect of radial pooling, spacing and head changes, not spacing alone.

Only once the protocol is frozen, run `python -u compare_trout.py test`
to score all four saved arms without fitting. Do not select a winner by test.
Do not move or change the V1 run or inputs. Historical experiments may have
seen some of the same fish; this is not an external cohort.
