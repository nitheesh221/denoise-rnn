Not stored in git. Put your own recordings here, then:

```bash
python3 scripts/infer.py --model pretrained --input audio_sample --output outputs/audio_sample_pretrained
```

This folder is noisy audio only. `infer.py` denoises every file directly in it. To score, put the clean files in a second folder with the same names and pass that folder as `--clean-dir`. `infer.py` does not read `features/`, `pcm/`, `manifest.csv`, or `mixes.csv`.

A built dataset is scored from its mixes, not from this folder:

```text
data/dataset/<name>/test/mixes/noisy/    --input
data/dataset/<name>/test/mixes/clean/    --clean-dir
```

Point `--input` at `noisy/`, not at `test/mixes`. Training data is prepared separately: the download writes `data/raw/online/speech` and `data/raw/online/noise`, and `build_dataset.py` turns those into the dataset. `--test-ratio 0` keeps train and val only. A test-only build is not a setting. The ratios are fractions from 0 to 1, so `--test-ratio 100` is not 100 files.

See README.md sections 8 and 12.
