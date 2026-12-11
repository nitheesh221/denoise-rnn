# ML-Studio Integration Requirements

Project: speech denoising by fine-tuning (or training from scratch) the Xiph RNNoise network.
The model has 2,884,769 weights (2 convolutions and 3 GRU layers of 384 units). It works on 48 kHz mono audio in 10 ms frames and predicts 32 band gains and a speech-activity (VAD) value per frame.

**Scope of ML-Studio for this project: training, testing (evaluation) and analysis.**
Datasets are made and uploaded in a separate data dashboard. ML-Studio never builds a dataset. The user picks a ready dataset in the ML-Studio flow, and ML-Studio passes that dataset's folder to the training command as `--dataset <folder>` (section 2.1).
The dataset-building scripts stay in the repository, but ML-Studio does not call them. How a dataset is downloaded and built is `data_studio_readme.md`. A variant of this document that also covers dataset building is `ml_studio_readme_with_data_prep.md`.

Items marked **TODO(measure)** are numbers nobody has measured yet (section 6.5). Everything else was taken from the code or from runs that were made.

---

## 1. How to run

### 1.1 One-time setup of the training image (Linux, Ubuntu tested)

```bash
sudo apt-get update
sudo apt-get install -y git wget build-essential autoconf automake libtool pkg-config ffmpeg python3-dev python3-pip python3-venv

git clone https://github.com/nitheesh221/denoise-rnn.git rnnoise_train
cd rnnoise_train

git clone https://gitlab.xiph.org/xiph/rnnoise.git rnnoise
cd rnnoise
git checkout 70f1d256acd4b34a572f999a05c87bf00b67730d   # upstream version these scripts were tested with
./autogen.sh        # also downloads the pretrained weights (about 60 MB) from media.xiph.org
./configure
make -j"$(nproc)"
cd ..

python3.10 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

The commands above are the tested route. For the image, training, evaluation and inference only use these parts of the upstream checkout: `src/*.c`, `include/`, `examples/rnnoise_demo.c`, `torch/rnnoise/` and the downloaded weights (`models/rnnoise10Gb_15.pth` and `rnnoise_data-<hash>.tar.gz`). `./configure` and `make` are not used by them (only by dataset building, which is not part of ML-Studio), so `./download_model.sh` can replace `./autogen.sh` and the two build steps. That shorter route was read from the code and has not been run end to end.

All commands run from the project folder (`rnnoise_train/`), never from inside `rnnoise/`.
The upstream checkout is expected at `./rnnoise`; set the environment variable `RNNOISE=/path/to/rnnoise` to put it somewhere else.

Check the setup:

```bash
ls rnnoise/models/rnnoise10Gb_15.pth rnnoise/rnnoise_data-*.tar.gz rnnoise/src/denoise.c rnnoise/torch/rnnoise/rnnoise.py
python3 scripts/evaluate.py --self-test            # ends with "self-test passed"
python3 -c "import torch; print(torch.__version__, torch.cuda.device_count(), 'GPU(s)')"
```

### 1.2 Python version and packages

Python 3.10 (tested). 3.9 and 3.11 should also work. 3.12 does not, because `numpy==1.24.3` has no wheel for it and needs `distutils`.
Pinned in `requirements.txt`:

| Package | Version | Used for |
| --- | --- | --- |
| `torch` | 2.5.1 (CUDA 12.1 build on Linux, from `https://download.pytorch.org/whl/cu121`) | training, checkpoint export |
| `tqdm` | 4.70.1 | progress bars |
| `numpy` | 1.24.3 (must stay below 2.0) | everything |
| `scipy` | 1.14.1 | resampling and STFT for the metrics |
| `pesq` | 0.0.4 | PESQ metric |
| `pystoi` | 0.4.1 | STOI metric |
| `matplotlib` | 3.9.4 | `train_report.html` and `inference_report.html` |
### 1.3 What must be compiled or installed on the system

| Item | Why |
| --- | --- |
| `gcc` (build-essential) | every checkpoint that is validated or used for inference is exported to C and compiled into a small denoiser (about 10 s, cached in `.cache/` by the checkpoint hash). **Needed at run time** |
| `python3-dev` | to compile the `pesq` package at install |
| `ffmpeg`, `ffprobe` | reads and writes audio files (validation pairs, inference input and output) |
| `git`, `wget` | cloning and downloading the weights |
| `autoconf`, `automake`, `libtool`, `pkg-config` | only for `./autogen.sh` as in the tested route; not needed at run time |
| network access to `media.xiph.org` (once, at image build) | the pretrained weights |

No CUDA extensions and no flash-attn.

### 1.4 Commands

`$DATASET` is the dataset folder picked in the flow (section 2.1). `$RUN` is the run folder ML-Studio creates.

#### Training

```bash
python3 scripts/train.py \
  --dataset "$DATASET" \
  --output "$RUN" \
  --gpus all \
  --epochs 15 --batch-size 16 --lr 1e-4 \
  --val-metrics pesq,stoi,si_sdr \
  --select-metric pesq --top-n 3 --last-n 2
```

Resume (the run folder must already exist, and `--epochs` is the number of the last epoch):

```bash
python3 scripts/train.py --dataset "$DATASET" --output "$RUN" \
  --resume "$RUN/checkpoints/last.pth" --epochs 30
```

Before training starts, `train.py` prints every parameter it will use and writes the same block to `$RUN/run_params.txt`.

#### Evaluation (held-out test pairs, trained model against the pretrained one)

```bash
T="$DATASET/test/mixes"

python3 scripts/infer.py --model "$RUN/checkpoints/best.pth" \
  --input "$T/noisy" --clean-dir "$T/clean" \
  --metrics pesq,stoi,si_sdr,fwsegsnr --plots \
  --output "$RUN/test_trained"

python3 scripts/infer.py --model pretrained \
  --input "$T/noisy" --clean-dir "$T/clean" \
  --metrics pesq,stoi,si_sdr,fwsegsnr --plots \
  --output "$RUN/test_pretrained"
```

Each run prints the mean of every metric (denoised and noisy input), writes per-file rows to `<output>/inference.csv`, and with `--plots` writes `<output>/analysis/inference_report.html`.
Side-by-side report of both runs:

```bash
python3 scripts/plot_inference.py --compare "$RUN/test_pretrained" "$RUN/test_trained" --labels pretrained trained --out "$RUN/test_compare"
```

Score one file by hand:

```bash
python3 scripts/evaluate.py --clean clean.wav --noisy noisy.wav --enhanced denoised.wav --metrics pesq,stoi,si_sdr,fwsegsnr
```

#### Analysis

```bash
python3 scripts/plot_run.py "$RUN"        # rebuilds $RUN/analysis/train_report.html from the logs; also works while training runs
```

`train.py` writes the same report itself at the end of training. Each report is one self-contained HTML file (no separate image files).

#### Inference

```bash
python3 scripts/infer.py --model "$RUN/checkpoints/best.pth" --input noisy.wav --output denoised.wav     # one file
python3 scripts/infer.py --model "$RUN/checkpoints/best.pth" --input <folder> --output outputs/<name>    # a folder (any format, rate, mono or stereo)
```

Output is 48 kHz mono WAV (add `--keep-input-rate` to write each file at its input rate).

To score a folder, `--input` is the noisy files and `--clean-dir` is the clean files with the same names. Section 2.9 is that layout. `infer.py` does not read `features/`, `pcm/`, `manifest.csv`, or `mixes.csv`.

---

## 2. Data

Datasets are built and uploaded in the data dashboard. This section is the contract: what a dataset folder must look like when ML-Studio hands it to the training command.

### 2.1 Connection to the training command

1. In the ML-Studio flow, the user picks a dataset from the data dashboard.
2. ML-Studio makes that dataset's folder available on the training machine (mounted or copied) and puts its absolute path in `$DATASET`.
3. The path goes to the command as `--dataset "$DATASET"`. Nothing else about the data is passed. `--dataset` fills in these paths itself:

| Derived path | Meaning | Needed for |
| --- | --- | --- |
| `$DATASET/features/train.f32` | training features | **always** (training stops without it) |
| `$DATASET/features/val.f32` | validation features | `val_loss` (optional) |
| `$DATASET/val/mixes.csv` and the audio files it names | validation clean/noisy pairs | `--val-metrics` (optional) |
| `$DATASET/test/mixes.csv` and `$DATASET/test/mixes/{clean,noisy}/` | held-out test pairs | evaluation after training (optional for training) |
| `$DATASET/dataset.json` | summary of the dataset | printed in the parameter block only (optional) |

The three first paths can also be given one by one (`--train-features`, `--val-features`, `--val-mixes`) when the dataset does not follow this layout.

### 2.2 Folder structure

```text
<dataset folder>/                       picked in the flow, becomes $DATASET
  features/
    train.f32                           REQUIRED   training features
    val.f32                             optional   validation features (for val_loss)
  val/
    mixes.csv                           optional   validation pairs (for --val-metrics)
    mixes/clean/<id>.wav                           clean reference of each pair
    mixes/noisy/<id>.wav                           noisy input of each pair, same length as the clean file
  test/
    mixes.csv                           optional   held-out test pairs (for evaluation)
    mixes/clean/<id>.wav
    mixes/noisy/<id>.wav
  dataset.json                          optional   counts and durations, shown in the parameter block
  manifest.csv, train/, pcm/ ...        not read by training, evaluation or inference (may be present)
```

Paths inside `mixes.csv` are relative to the folder that contains the csv (`val/` or `test/`).
Audio files can be any format that ffmpeg reads and any sample rate; they are converted to 48 kHz mono when loaded. 48 kHz mono 16-bit WAV is what the data dashboard is expected to deliver.

### 2.3 File formats

**`features/train.f32`, `features/val.f32`:** raw little-endian float32, no header. Each 10 ms frame is 98 values: 65 input features, then 32 target band gains, then 1 VAD label. One training item is 2,000 consecutive frames (20 s), so the file size is `sequences x 2000 x 98 x 4` bytes (1,000 sequences = 784,000,000 bytes). A trailing partial sequence is ignored. The features must be in the RNNoise `dump_features` format; features in any other layout will train without an error and give a useless model.

**`mixes.csv`:** one row per clean/noisy pair.

| Column | Needed | Content |
| --- | --- | --- |
| `id` | yes | unique pair name; used in the results tables |
| `clean` | yes | path of the clean wav, relative to the csv |
| `noisy` | yes | path of the noisy wav, relative to the csv |
| `snr_db` | recommended | SNR of the noisy mix in dB. Used by the by-SNR plot in `train_report.html`; without it that plot is skipped |
| other columns | no | ignored (for example `speech_source`, `noise_source`, `duration_s`) |

The clean and noisy file of a pair must have the same length and be time-aligned.

The by-SNR plot in the test evaluation (`inference_report.html`) reads the SNR from the **file name** instead: a name that contains `snr<number>` (for example `..__snr5.wav`, `..__snr0.wav`). Without that, the other plots still work and the by-SNR plot is skipped. The clean and noisy files of a pair must also have the same file name, because `infer.py --clean-dir` matches them by name.

**`dataset.json`** (optional): only the `counts` entry is read, for the parameter block. Any other content is ignored.

### 2.4 Example record

One row of `val/mixes.csv` (the rest of the file has the same columns):

```text
id,clean,noisy,snr_db,speech_source,noise_source,duration_s
tem_00682_00520512236__65808__3bagbrew__talking-traffic-lights2__snr5,mixes/clean/tem_00682_00520512236__65808__3bagbrew__talking-traffic-lights2__snr5.wav,mixes/noisy/tem_00682_00520512236__65808__3bagbrew__talking-traffic-lights2__snr5.wav,5.0,/data/clean/tem_00682_00520512236.wav,/data/noise/65808__3bagbrew__talking-traffic-lights2.wav,12.288
```

One training item (what `features/train.f32` contains), per frame: 65 input features, 32 target gains, 1 VAD label (floats).

### 2.5 Preprocessing and splits

- **Preprocessing in ML-Studio: none.** Every step that turns audio into features and pairs is done in the data dashboard before the dataset is offered.
- **Splits:** the dataset arrives already split. ML-Studio does not make or change splits:

| Part of the dataset | Used for |
| --- | --- |
| `features/train.f32` | what the model learns from |
| `features/val.f32` | `val_loss` after each epoch |
| `val/mixes.csv` | the quality metrics (PESQ, STOI, SI-SDR, ...) that rank the checkpoints |
| `test/mixes.csv` | final evaluation only. `train.py` never reads it |

For a trustworthy test score the data dashboard should keep the speakers and noise files of val and test out of train.

### 2.6 What works with which parts

| Dataset has | Allowed | Not possible |
| --- | --- | --- |
| `train.f32` only | training; checkpoints ranked by `train_loss` (the weakest choice, it cannot show overfitting) | `val_loss`, `--val-metrics`, evaluation |
| + `val.f32` | `val_loss`; `--select-metric val_loss` | `--val-metrics` |
| + `val/mixes.csv` | `--val-metrics pesq,stoi,si_sdr,fwsegsnr`; `--select-metric pesq` | |
| + `test/mixes.csv` | evaluation of the trained model against the pretrained one (section 1.4) | |

A dataset with all four parts is the full flow.

### 2.7 Check before training

Run this on `$DATASET` before starting; it prints the numbers that the training banner will use and lists problems. (Tested on a dataset folder with 100 train sequences, 20 val sequences and 32 val and test pairs, and with one deliberately missing file.)

```bash
python3 - "$DATASET" <<'PY'
import csv, sys
from pathlib import Path
d = Path(sys.argv[1]); seq = 2000 * 98 * 4; problems = []
def sequences(p):
    return p.stat().st_size // seq if p.is_file() else None
train, val = d / "features" / "train.f32", d / "features" / "val.f32"
print("train sequences:", sequences(train), "| val sequences:", sequences(val))
if not train.is_file(): problems.append("features/train.f32 is missing")
elif train.stat().st_size % seq: problems.append("train.f32 is not a whole number of 2000-frame sequences")
for split in ("val", "test"):
    table = d / split / "mixes.csv"
    if not table.is_file():
        print(f"{split}: no mixes.csv ({'validation metrics' if split == 'val' else 'test evaluation'} not possible)"); continue
    rows = list(csv.DictReader(open(table)))
    missing = [r[c] for r in rows for c in ("clean", "noisy") if not (table.parent / r[c]).is_file()]
    print(f"{split}: {len(rows)} clean/noisy pairs, {len(missing)} files missing")
    if missing: problems.append(f"{split}/mixes.csv points to missing files, for example {missing[0]}")
print("PROBLEMS:", problems or "none")
PY
```

Also remember: `--batch-size` x number of GPUs must not exceed the number of training sequences (section 6.4).

### 2.8 How the dataset is prepared for training

ML-Studio does not run these steps. The data dashboard does, and the folder it hands over is what section 2.1 reads.

`scripts/download_small_dataset.py` writes wavs. It does not split train, val, and test, and it does not write features. `scripts/build_dataset.py` does not look the download up. The two folders are passed in:

| Download output | Build argument |
| --- | --- |
| `data/raw/online/speech/` | `--speech-dir` |
| `data/raw/online/noise/` | `--noise-dir` |

```bash
python3 scripts/download_small_dataset.py --root . \
  --speech-count 300 --noise-count 100 --noise-seconds 15

python3 scripts/build_dataset.py \
  --speech-dir data/raw/online/speech \
  --noise-dir  data/raw/online/noise \
  --out data/dataset/online_300 \
  --train-sequences 1000 --val-sequences 100 \
  --jobs 8
```

| Download argument | Default | What it does |
| --- | --- | --- |
| `--root` | required | the project folder. Output goes under `<root>/data` |
| `--speech-count` | 30 | how many CMU Arctic utterances to keep |
| `--noise-count` | 25 | how many noise clips to cut |
| `--noise-seconds` | 15 | length of each noise clip |

Your own recordings skip the download. One folder of clean speech and one folder of noise are enough.

`--val-ratio` and `--test-ratio` are fractions from 0 to 1. `0.15` is 15% of the files. They are not percentages and not file counts. `--test-ratio 100` does not mean 100 files, and `--test-ratio 1` stops, because train must keep at least one speech file and one noise file. The default is 70% train, 15% val, 15% test.

**Train and val only.** `--test-ratio 0` keeps the would-be test files in train. `features/train.f32`, `features/val.f32`, and `val/mixes/` are written. `test/mixes/` is not. Empty `test/` folders are created. The val pairs both rank `best.pth` and are the only score you can report.

**Mostly test, no training features.** A test-only dataset is not a setting. `--val-ratio 0 --test-ratio 0.99 --skip-features` puts 99% of the files in test and skips `train.f32` and `val.f32`. With 300 speech files and 100 noise files, 3 speech files and 1 noise file stay in train, and test gets 1,188 pairs. That folder cannot be trained on. Score it as in section 2.9.

**What `--dataset` reads.** `features/train.f32`, `features/val.f32`, and `val/mixes.csv`. Not the raw download folders, and not `test/`.

### 2.9 Data folder inference needs

```text
<dataset>/test/mixes/
  noisy/   --input
  clean/   --clean-dir, same file names
```

```bash
T="$DATASET/test/mixes"
python3 scripts/infer.py --model "$RUN/checkpoints/best.pth" \
  --input "$T/noisy" --clean-dir "$T/clean" \
  --output "$RUN/test_trained" --metrics pesq,stoi,si_sdr,fwsegsnr --plots
```

| Rule | What it means |
| --- | --- |
| `--input` is the noisy folder | every audio file directly in that folder is denoised. Sub-folders are skipped unless you pass `--recursive` |
| `--clean-dir` is the clean folder | a score is computed only when a clean file has the same name |
| Same names, not the CSV | `mixes.csv` is not read. The file name is the link between the two sides |
| One file is enough | `--input noisy.wav --output denoised.wav` denoises that file. Scores still need `--clean-dir` and `--metrics` |
| Accepted types | `.wav .flac .mp3 .ogg .m4a .aac .opus .webm .wma`, any sample rate, mono or stereo. The output is 48 kHz mono wav unless you pass `--keep-input-rate` |
| No clean file | the file is still denoised and written. PESQ, STOI, SI-SDR, and fwSegSNR are skipped. `dnsmos` still runs and writes `dnsmos_ovrl` |

Do not pass `--input` as `test/mixes`. That folder holds `clean/` and `noisy/` as sub-folders, so without `--recursive` nothing is found, and with `--recursive` the clean files would be denoised too. A dataset built with `--test-ratio 0` has no `test/mixes/`; score `val/mixes/noisy` against `val/mixes/clean` instead, and remember those pairs also picked the checkpoint.

---

## 3. Model and hardware

**Base models**

| `--init` | Weights | Source |
| --- | --- | --- |
| `pretrained` (default) | `rnnoise/models/rnnoise10Gb_15.pth` (the released RNNoise model) | downloaded at image build from `media.xiph.org` |
| path to a `.pth` | any checkpoint written by this project (for example `<run>/checkpoints/best.pth`, to continue from an earlier run) | local |
| `none` | random initialisation (use `--lr 1e-3`) | |

No Hugging Face or GCS model is used. The network size is fixed by the checkpoint (`--cond-size 128`, `--gru-size 384`).

**GPU**

| GPU | T4 | A100 | A10 | L4 | H100 | B200 | RTX PRO 6000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Compute capability | 7.5 | 8.0 | 8.6 | 8.9 | 9.0 | 10.0 | 12.0 |
| Status | expected to work | expected to work | expected to work | **tested** (2 x L4) | expected to work | not supported by the pinned PyTorch | not supported by the pinned PyTorch |

- Nothing in the code needs a minimum compute capability: no bf16, no flash-attn, no custom CUDA kernels. The limit comes only from the PyTorch build, `torch==2.5.1` with CUDA 12.1, which contains kernels for compute capability 5.0 to 9.0. Compute capability 10.0 and 12.0 need a newer PyTorch build (CUDA 12.8), which has not been tried.
- Only 2 x L4 (8.9) were used so far. The other "expected to work" entries are inferred from the PyTorch build, not tested.
- Training also runs on CPU (`--gpus cpu`), much slower.
- **Software versions:** PyTorch 2.5.1 with the CUDA 12.1 runtime and the cuDNN that ships inside the wheel (no separate CUDA toolkit install is needed). The NVIDIA driver must support CUDA 12.x (525 or newer). NCCL ships with the wheel.
- **Minimum GPU memory:** **TODO(measure).** The network is small (2.9 M weights). The default batch of 16 sequences x 2,000 frames per GPU is estimated at about 2 GB, which is not measured yet.
- **Precision:** fp32 only. There is no autocast, bf16 or fp16 path.
- **Multi-GPU:** supported on one machine with PyTorch DistributedDataParallel (one process per GPU via `mp.spawn`, NCCL backend; gloo on CPU). Chosen with `--gpus` (`auto`, `all`, `0`, `0,1`, `cpu`). `--batch-size` is per GPU. Validation runs on the first GPU only. DeepSpeed and multi-node are not supported.
- **Disk and memory on the training machine:** the training features are memory-mapped, so they do not have to fit in RAM. Space is needed for the dataset (1,000 training sequences = 784 MB) and the run folder (each checkpoint is about 12 MB, and `last.pth` about 35 MB because it also holds the optimizer state; these sizes follow from the 2.9 M weights and have not been checked on disk).
- **Tokens or credentials:** none are needed. The only download is the pretrained weights from `media.xiph.org`, at image build time. Nothing must be put in the code or README.

---

## 4. Outputs and metrics

### 4.1 Files training writes

```text
<run folder>/
  config.json                  all arguments, devices, environment, derived plan        (at start)
  run_params.txt               the parameter block printed before training              (at start)
  train_log.csv                one row per epoch                                        (each epoch)
  val_metrics_per_file.csv     one row per validation pair and validated epoch          (each epoch)
  top_n.csv                    current ranking of the kept checkpoints                  (each epoch)
  checkpoints/
    best.pth                   FINAL MODEL: the rank-1 checkpoint
    epoch_XXX.pth              the other kept top-N epochs (ranked by --select-metric)
    last.pth                   newest epoch with optimizer state, for --resume
    last_n/epoch_XXX.pth       the N newest epochs, only with --last-n N (N above 1)
  val_audio/epoch_XXX/*.wav    only with --save-val-audio
  analysis/train_report.html   one self-contained page with all training plots, findings and settings (at the end)
```

If no trained epoch beats the starting model on the selection metric, `best.pth` is the `--init` model (epoch 0 takes part in the ranking).
The evaluation commands in section 1.4 add `test_trained/`, `test_pretrained/` and `test_compare/` inside the run folder, each with an `inference.csv` and an HTML report.

### 4.2 Load the final model

A checkpoint is a normal upstream RNNoise `.pth`: `{"model_args", "model_kwargs", "state_dict", "epoch"}`.
This snippet was run against a checkpoint written in this format:

```python
import sys, torch
sys.path.insert(0, "rnnoise/torch/rnnoise")        # the upstream checkout
import rnnoise

ckpt = torch.load("<run folder>/checkpoints/best.pth", map_location="cpu", weights_only=False)
model = rnnoise.RNNoise(*ckpt["model_args"], **ckpt["model_kwargs"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

# features: (batch, frames, 65); returns gains (batch, frames-4, 32) and vad (batch, frames-4, 1)
with torch.no_grad():
    gains, vad, _ = model(torch.zeros(1, 100, 65))
```

To denoise audio use `scripts/infer.py --model <checkpoint> ...` (section 1.4). It exports the checkpoint to C, compiles the real-time RNNoise denoiser and runs it. The raw network above only predicts gains from features.

### 4.3 Metrics shown live during training

| Name | When | Where it is |
| --- | --- | --- |
| `loss` (running batch loss) | every step | progress bar of `train.py` |
| `train_loss`, `train_gain_loss`, `train_vad_loss` | every epoch | `train_log.csv` and the `[epoch N]` line |
| `val_loss`, `val_gain_loss`, `val_vad_loss` | every `--val-every` epochs (default every epoch) | same |
| `pesq`, `stoi`, `si_sdr`, `fwsegsnr` (mean over the validation pairs), `si_sdri`, and the same value for the noisy input (`<metric>_noisy`) | every validated epoch, if set in `--val-metrics` | same |
| `lr`, `epoch_seconds`, `val_seconds`, `score` (the selection metric) | every epoch | same |

`train_log.csv` is appended after each epoch, so it can be read while the run is going.

### 4.4 Final evaluation metrics

Computed on the held-out test pairs by `scripts/infer.py --clean-dir ... --metrics ...`, as the mean over files, for the denoised output and for the noisy input. All are computed at 16 kHz (audio is resampled with `scipy.signal.resample_poly`). **All are higher-is-better.**

| Metric | How computed | Range |
| --- | --- | --- |
| `pesq` | wideband PESQ, ITU-T P.862.2 (`pesq` package) against the clean file | 1.0 to 4.5 |
| `stoi` | short-time objective intelligibility (`pystoi`) | 0 to 1 |
| `si_sdr` | scale-invariant signal-to-distortion ratio, dB | about -20 to 30 |
| `si_sdri` | `si_sdr` of the denoised file minus `si_sdr` of the noisy file, dB | positive = improved |
| `fwsegsnr` | frequency-weighted segmental SNR, dB | -10 to 35 |
The trained model is better than the pretrained one when PESQ, STOI, fwSegSNR and SI-SDRi are all higher on the test pairs. The default checkpoint ranking metric is `pesq` when it is requested.

---

## 5. Parameters

Level: **Basic** = always shown, **Advanced** = after "Show advanced options", **Expert** = rarely changed. A hidden setting keeps its default.
`--dataset` and `--output` are set by ML-Studio (the dataset picked in the flow, and the run folder).

### 5.1 `scripts/train.py` (training)

| Name | What it does | Default | Allowed values | Level / depends on |
| --- | --- | --- | --- | --- |
| `--dataset` | dataset folder picked in the flow (section 2) | none | folder with the layout of section 2.2 | set by ML-Studio |
| `--output` | run folder (must be new unless `--resume`) | required | path | set by ML-Studio |
| `--init` | starting weights | `pretrained` | `pretrained`, a `.pth` path, `none` | Basic |
| `--epochs` | number of the last epoch | 10 | int >= 1 | Basic |
| `--batch-size` | sequences per GPU per step | 16 | int >= 1; **training sequences / number of GPUs must be at least this** | Basic |
| `--lr` | starting learning rate | 1e-4 (fine-tune). Use 1e-3 with `--init none` | float > 0 | Basic |
| `--gpus` | devices | `auto` | `auto`, `all`, `cpu`, or list such as `0` or `0,1` | Basic |
| `--val-metrics` | audio metrics computed on the val pairs each validated epoch | `none` | `none`, `all`, or a list from `pesq,stoi,si_sdr,fwsegsnr,dnsmos` | Basic; needs `val/mixes.csv`. `dnsmos` also needs the ONNX file below |
| `--dnsmos-onnx` | DNSMOS model file | `models/dnsmos/sig_bak_ovr.onnx` | file | Expert; only when `dnsmos` is requested. Logged column is `dnsmos_ovrl` |
| `--select-metric` | value that ranks checkpoints | `auto` (pesq, else first metric, else val_loss, else train_loss) | `auto`, `val_loss`, `train_loss`, `pesq`, `stoi`, `si_sdr`, `si_sdri`, `fwsegsnr`, `dnsmos_ovrl` | Basic; the metric must be in `--val-metrics` (`val_loss` needs `features/val.f32`) |
| `--top-n` | best checkpoints to keep | 3 | int >= 1 | Advanced |
| `--last-n` | newest epochs to keep in `checkpoints/last_n/` (1 = `last.pth` only) | 1 | int >= 1 | Advanced |
| `--val-every` | validate every N epochs (the last epoch always) | 1 | int >= 1 | Advanced |
| `--val-max-files` | score at most N val pairs per epoch (0 = all) | 0 | int >= 0 | Advanced; only with `--val-metrics` |
| `--resume` | continue from `<run>/checkpoints/last.pth` | none | checkpoint file | Advanced |
| `--lr-decay` | learning-rate decay per step | 5e-5 | float >= 0 | Advanced |
| `--gamma` | perceptual exponent of the gain loss | 0.25 | float > 0 | Advanced |
| `--seed` | random seed | 42 | int | Advanced |
| `--num-workers` | data-loader processes per GPU | 4 | int >= 0 | Advanced |
| `--sparsity` | `keep` = keep the zero pattern of `--init`; `schedule` = upstream sparsity schedule; `none` = dense | `keep` | `keep`, `schedule`, `none` | Advanced |
| `--save-every` | also keep every N-th epoch (0 = off) | 0 | int >= 0 | Expert |
| `--patience` | stop when the best checkpoint has not changed for N validated epochs (0 = off) | 0 | int >= 0; needs a validation metric in `--select-metric`, not `train_loss` | Advanced |
| `--no-baseline` | skip the epoch-0 validation of `--init` | off | flag | Expert |
| `--save-val-audio` | keep denoised val audio for every validated epoch | off | flag | Expert |
| `--no-plots` | skip `train_report.html` | off | flag | Expert |
| `--sequence-length` | frames per training item | 2000 | int >= 1 | Expert; keep 2000 unless the features were made for another length |
| `--cond-size`, `--gru-size` | network widths | from `--init` (128, 384) | int | Expert; change only with `--init none` |
| `--train-features`, `--val-features`, `--val-mixes` | explicit file paths instead of the paths derived from `--dataset` | derived from `--dataset` | files | Expert |
| `--rnnoise-dir` | upstream checkout | `./rnnoise` or `$RNNOISE` | folder | Expert |

### 5.2 `scripts/infer.py` (evaluation and inference)

| Name | What it does | Default | Allowed values | Level / depends on |
| --- | --- | --- | --- | --- |
| `--model` | model to use | required | `pretrained`, a `.pth` path, or a folder with `rnnoise_data.c/.h` | Basic |
| `--input` | one audio file or a folder | required | path | Basic |
| `--output` | output folder (or `.wav` path for one file) | required | path | Basic |
| `--clean-dir` | clean references with the same file names | none | folder (`$DATASET/test/mixes/clean`) | Basic; needed for pesq, stoi, si_sdr, fwsegsnr. Not needed for `dnsmos` |
| `--metrics` | metrics to compute | `none` | `none`, `all`, or a list from `pesq,stoi,si_sdr,fwsegsnr,dnsmos` | Basic |
| `--dnsmos-onnx` | DNSMOS model file | `models/dnsmos/sig_bak_ovr.onnx` | file | Expert; only for `dnsmos`. Logged column is `dnsmos_ovrl` |
| `--plots` | write `analysis/inference_report.html` | off | flag | Basic |
| `--plot-best` | waveform and spectrogram plots for the N files that improved most | 2 | int >= 0 | Advanced; only with `--plots` |
| `--plot-worst` | same for the N files that improved least or got worse | 2 | int >= 0 | Advanced; only with `--plots` |
| `--plot-seconds` | seconds of each file shown in those plots | 10 | float > 0 | Advanced; only with `--plots` |
| `--recursive` | also process sub-folders | off | flag | Advanced |
| `--keep-input-rate` | write each output at its input sample rate | off (48 kHz) | flag | Advanced |
| `--csv` | results CSV path | `<output>/inference.csv` | path | Expert |
| `--rnnoise-dir`, `--cache-dir` | upstream checkout, compiled-model cache | `./rnnoise`, `./.cache` | folders | Expert |

### 5.3 `scripts/plot_run.py` and `scripts/plot_inference.py --compare` (analysis)

| Name | What it does | Default | Allowed values | Level |
| --- | --- | --- | --- | --- |
| `plot_run.py <run>` | build `train_report.html` for a run folder | required | run folder | Basic |
| `plot_run.py --out` | output folder | `<run>/analysis` | path | Expert |
| `plot_inference.py --compare` | compare several inference folders or `inference.csv` files | | one or more paths | Basic |
| `plot_inference.py --labels` | names of the compared runs | folder names | one name per run | Advanced |
| `plot_inference.py --out` | folder for `compare_report.html` | required | path | Basic |

---

## 6. Tests to run after integration

All tests use a ready dataset from the data dashboard. A dataset for the smoke test needs all four parts of section 2.6.

### 6.1 Smoke test

Use a small dataset with these properties: 100 to 1,000 training sequences, 20 to 100 validation sequences, at least 4 validation pairs and 4 test pairs. Then:

```bash
python3 scripts/train.py --dataset "$DATASET" --output "$RUN" \
  --gpus 0,1 --epochs 1 --val-metrics pesq --val-max-files 4
```

(use `--gpus 0` on a 1-GPU machine, and `--batch-size 8` if the dataset has about 100 training sequences).

Time: training is a few seconds per epoch plus about 10 s per validation (the denoiser is compiled each time), so the smoke test takes a few minutes.

Pass when all of these hold:
- The parameter block prints, epoch 0 (the pretrained model) is validated, then epoch 1, and the run ends with `done. run folder: ...`.
- `$RUN` has `checkpoints/best.pth`, `checkpoints/last.pth`, `train_log.csv`, `top_n.csv`, `config.json`, `run_params.txt` and `analysis/train_report.html`.
- After 1 epoch `val_loss` is expected to be below the epoch-0 `val_loss`, and `pesq` at least the epoch-0 value minus 0.1.

Values seen on 2 x L4 (use them for the size of the numbers, not as exact targets, because the mixes are random and GPU runs are not bit-identical):
- Example output shown in README section 9.1 (a 1,000-sequence set, batch 16, 2 GPUs): epoch 0 `val_loss` 0.1687 and PESQ 2.58; epoch 1 `train_loss` 0.0874, `val_loss` 0.1188, PESQ 2.64.
- 30 epochs on that kind of small set: `train_loss` 0.050 at the end, `val_loss` flat at about 0.082 to 0.083, PESQ peaking near epoch 8 to 9 at about 2.57. This is the expected shape: an early plateau, because the data set is small.
- A 100-sequence dataset, `--epochs 15 --batch-size 8`, 2 x L4: 6 steps per epoch, end of run `val_loss` 0.089, PESQ 2.34, STOI 0.915, SI-SDR 12.4 dB (SI-SDRi 4.9 dB) on 4 val pairs.

### 6.2 Cases that must work

| Case | How |
| --- | --- |
| Fine-tune the pretrained model | `--init pretrained` (default), `--lr 1e-4` |
| Train from random weights | `--init none --lr 1e-3` |
| Continue from an earlier run's weights | `--init <run>/checkpoints/best.pth` |
| Sparsity options | `--sparsity keep`, `schedule`, `none` |
| 1 GPU | `--gpus 0` |
| Multi-GPU (DDP) | `--gpus 0,1` or `--gpus all` |
| CPU | `--gpus cpu` (tiny dataset only) |
| Resume from a checkpoint | `--resume <run>/checkpoints/last.pth --epochs <larger number>`, and also from a file in `checkpoints/last_n/` |
| Top-N and last-N checkpoints | `--top-n 3 --last-n 2`; check `top_n.csv` and `checkpoints/last_n/` |
| Early stopping | `--patience 2`: training stops after 2 validated epochs without a new best, the log prints `early stop after epoch E` and `stopped early at epoch E of N` |
| Datasets with fewer parts | `train.f32` only (ranked by `train_loss`); with `val.f32` (`--select-metric val_loss`); without `test/` (training works, evaluation is not offered) |
| Dataset check | the check in section 2.7 prints the right numbers and catches a missing file |
| Evaluate a trained model | the evaluation commands in section 1.4; compare with `--model pretrained` |
| Load the final model and predict | the Python snippet in section 4.2, and `infer.py --model best.pth` on one file |
| Analysis | `analysis/train_report.html` is written after training and by `plot_run.py`; `inference_report.html` with `--plots`; `compare_report.html` with `--compare` |

LoRA and other fine-tuning methods do not apply: the whole network (2.9 M weights) is always trained.

### 6.3 Reference run

| Item | Value |
| --- | --- |
| Config | a 100-sequence dataset, `--batch-size 8`, 2 x L4, fp32 |
| Training speed | about 6.7 steps per second (6 steps per epoch) |
| Validation cost | every validated epoch exports and compiles a denoiser (about 10 s) and scores all val pairs, so validation takes longer than the training steps on a small dataset |
| GPU memory | **TODO(measure)** |
| Total time for a stated config | **TODO(measure)** |

### 6.4 Known limits

- `--batch-size` x number of GPUs must not exceed the number of training sequences, otherwise there are 0 steps per epoch and training stops (`train.py` prints a warning first). Lower `--batch-size` or use a dataset with more sequences.
- `--output` must be a new folder unless `--resume` is given.
- `--val-metrics` needs `val/mixes.csv`; `--select-metric` must be one of the requested metrics (`val_loss` needs `features/val.f32`).
- Features must be in the 98-value RNNoise layout (section 2.3); a different layout is not detected and gives a useless model.
- Audio is always 48 kHz mono 16-bit inside the model. Input of any rate is converted; a lower-rate source has no content above its own limit.
- Needs Python 3.9 to 3.11 and `numpy<2`.
- `torch==2.5.1` with CUDA 12.1 does not support compute capability 10.0 or 12.0 (B200, RTX PRO 6000).
- Validation and inference compile C code with `gcc` at first use of a checkpoint (about 10 s each).
- Training on very few speakers or a few noise types overfits early. The report's "Findings" section points this out.
- Checkpoints are saved as pickled dictionaries; `torch.load(..., weights_only=False)` is required with newer PyTorch versions.

### 6.5 Still to be measured

Two values above are not measured yet. They can be filled in from one real run:

```bash
# in a second terminal while train.py runs: peak GPU memory per GPU
nvidia-smi --query-gpu=index,name,memory.used --format=csv -l 5
# total time: the "[epoch N]" lines and the epoch_seconds and val_seconds columns of train_log.csv
column -s, -t < "$RUN/train_log.csv" | less -S
```

Record the GPU model, `--batch-size`, `--gpus`, number of sequences, the peak `memory.used` and the total time for the run.
