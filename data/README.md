Created on your machine, not stored in git.

- `data/downloads/` and `data/raw/online/` come from `scripts/download_small_dataset.py`
- `data/raw/local/` is where you put your own clean speech and noise
- `data/dataset/<name>/` comes from `scripts/build_dataset.py`

## Training data preparation

The download writes wavs only. Pass them to the build. The build does not find them on its own.

| Download output | Build argument |
| --- | --- |
| `data/raw/online/speech/` | `--speech-dir` |
| `data/raw/online/noise/` | `--noise-dir` |

`--val-ratio` and `--test-ratio` are fractions from 0 to 1. `0.15` is 15% of the files. They are not percentages and not file counts. `--test-ratio 100` is not 100 files, and `--test-ratio 1` stops, because train must keep at least one speech file and one noise file. The default is 70% train, 15% val, 15% test.

**Train and val only.** `--test-ratio 0`. The would-be test files stay in train. `features/train.f32`, `features/val.f32`, and `val/mixes/` are written. `test/mixes/` is not. Empty `test/` folders are created. The val pairs both pick `best.pth` and are the only score you can report.

**Mostly test, no training features.** A test-only dataset is not a setting. `--val-ratio 0 --test-ratio 0.99 --skip-features` puts 99% of the files in test and skips the `.f32` files. With 300 speech files and 100 noise files, 3 speech files and 1 noise file stay in train, and test gets 1,188 pairs.

**What training reads.** `train.py --dataset <folder>` uses `features/train.f32`, `features/val.f32`, and `val/mixes.csv`. It does not read `data/raw/` and it does not read `test/`.

## Inference data folder

`infer.py` does not read `features/`, `pcm/`, `manifest.csv`, or `mixes.csv`. It needs two folders of audio with the same file names:

```text
data/dataset/<name>/test/mixes/
  noisy/    --input
  clean/    --clean-dir
```

Point `--input` at `test/mixes/noisy`, not at `test/mixes`. A build with `--test-ratio 0` has no `test/mixes/`; score `val/mixes/noisy` against `val/mixes/clean` instead.

See `README.md` sections 6, 8, and 12, and `docs/data_studio_readme.md`.
