Not stored in git. train.py creates runs/<name>/ with checkpoints and CSV logs.
The file to use for inference is runs/<name>/checkpoints/best.pth.

Training reads the dataset, not this folder: `features/train.f32`, `features/val.f32`, and `val/mixes.csv`. `--test-ratio 0` builds train and val only. A test-only dataset is not a setting. `--val-ratio` and `--test-ratio` are fractions from 0 to 1, so `--test-ratio 100` is not 100 files.

Inference does not read `features/`, `pcm/`, `manifest.csv`, or `mixes.csv`. Score a dataset with:

```text
data/dataset/<name>/test/mixes/noisy/    --input
data/dataset/<name>/test/mixes/clean/    --clean-dir, same file names
```

Point `--input` at `noisy/`, not at `test/mixes`. A dataset built with `--test-ratio 0` has no test mixes; score `val/mixes/noisy` against `val/mixes/clean` instead.

See README.md sections 8, 9, and 12.
