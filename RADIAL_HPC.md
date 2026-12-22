# Trout: DINO ViT + radial growth patterns

Use the integrated GT/labeled.csv and original directory layout. No Qwen or old
checkpoints required. Use Python 3.9+ with CUDA PyTorch (e.g. 2.8), matching
torchvision, transformers 4.57.6, numpy, pandas, scipy, scikit-learn, Pillow and tqdm.
Run from the repository on an allocated GPU node. Allow network access to
download the pinned DINO model or prepopulate the Hugging Face cache.

```bash
export ROOT=/cluster/pixstor/hdtg3-lab/jlc3q/Trout
export HF_HOME="/local/scratch/$USER/trout_hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HF_HUB_CACHE"
python trout_radial.py check
python -u trout_radial.py train --batch-size 16
```

Default output: $ROOT/model_outputs/vit_radial_v1. Training refuses an existing
directory; choose a new --out for retries. Use the same --out for test.
For a different data location set --root explicitly as well as --out.
Check verifies paths, CSV constraints and split feasibility, not file contents.
Default 448 pixels, 40 epochs maximum, patience 6. Reduce batch size for GPU memory.
Previews are sampled from training only, named by target and river. Red is the
estimated focus (or fallback), cyan shows 12 of 48 rays, yellow shows candidate
dark lines. Inspect before relying on results.

After locking settings run once:
```bash
python -u trout_radial.py test
```

- Group by fish_key, approximately 64/16/20 percent of fish. Search 300 seeded
  group partitions for image class balance at each cut. Not a river holdout.
  Image IDs, not repeated scale filenames, identify records. This new partition
  is not independent of all prior experiments on the same individuals.
- Targets 0 through 3 are individual ages, 4 is **all ages >=4 including 6**,
  5 is the internal pipeline Bad code (not age five). Raw class stays in CSV.
  Updated fish-level labels are included. No unknown or excluded images.
- Frozen DINO-S/16 CLS plus patch means in eight focus-to-frame bands,
  fused with 41 features: focus-fit flag and per-band ray coverage, mean
  candidate gap count and three gap quantiles. Spacing is normalized by
  distance to frame, not a segmented scale edge. Debris, background,
  magnification and off-center scales can bias these features. No annulus
  locations are supervised; this is not a validated ring counter.
- Fresh quality and age heads with training-only standardization, inverse
  square-root class weights and separate validation macro-F1 selection.
  Age head selection uses GT-readable validation examples independently.
  Pipeline evaluation applies the predicted gate first. Bad predictions
  have blank age; GT-bad errors are scored even if the gate passes them.
  age_passed reports only GT-readable gate passes. See metrics JSON for
  coverage, Bad pass rate and age accuracy counting false rejections.
  Confusion CSVs use true rows and predicted columns. All metrics are per image.
- Use split.csv, config.json and both .pt files together. Testing reloads
  the pinned public encoder and checks GT and split hashes.
