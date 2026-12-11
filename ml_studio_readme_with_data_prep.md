# ML-Studio Integration Requirements (variant that includes dataset building)

> This is the longer variant that also covers building the dataset (`build_dataset.py`, noise and speech preparation, splits).
> The file to use when datasets come from a separate data dashboard is `ml_studio_readme.md`.

Project: speech denoising by fine-tuning (or training from scratch) the Xiph RNNoise network.
The model has 2,884,769 weights (2 convolutions and 3 GRU layers of 384 units). It works on 48 kHz mono audio in 10 ms frames and predicts 32 band gains and a speech-activity (VAD) value per frame.

Items marked **TODO(measure)** are numbers nobody has measured yet. They are listed in section 6 under "Still to be measured". Everything else below was taken from the code or from runs that were made.

---

## 1. How to run

### 1.1 One-time setup (Linux, Ubuntu tested)

```bash
sudo apt-get update
sudo apt-get install -y git wget build-essential autoconf automake libtool pkg-config ffmpeg python3-dev python3-pip python3-venv

git clone https://github.com/nitheesh221/denoise-rnn.git rnnoise_train
cd rnnoise_train

git clone https://gitlab.xiph.org/xiph/rnnoise.git rnnoise
cd rnnoise
git checkout 70f1d256acd4b34a572f999a05c87bf00b67730d   # upstream version these scripts were tested with
./autogen.sh        # also downloads the pretrained weights (about 80 MB) from media.xiph.org
./configure
make -j"$(nproc)"
cd ..

python3.10 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

All commands below run from the project folder (`rnnoise_train/`), never from inside `rnnoise/`.
The upstream checkout is expected at `./rnnoise`. Set the environment variable `RNNOISE=/path/to/rnnoise` to put it somewhere else.

Check the setup:

```bash
ls rnnoise/dump_features rnnoise/examples/rnnoise_demo rnnoise/models/rnnoise10Gb_15.pth rnnoise/rnnoise_data-*.tar.gz   # all four must exist
python3 scripts/evaluate.py --self-test                                                                              # ends with "self-test passed"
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
| `gcc`, `make`, `autoconf`, `automake`, `libtool`, `pkg-config` | build upstream RNNoise (`./autogen.sh`, `./configure`, `make`). This produces `rnnoise/dump_features`, which `build_dataset.py` needs |
| `gcc` (again, at run time) | every checkpoint that is validated or used for inference is exported to C and compiled into a small denoiser (about 10 s, cached in `.cache/` by the checkpoint hash) |
| `python3-dev` | to compile the `pesq` package |
| `ffmpeg`, `ffprobe` | reads and writes every audio format and resamples to 48 kHz mono |
| `git`, `wget` | cloning and downloading |
| network access to `media.xiph.org` (once) | `./autogen.sh` downloads the pretrained weights |

No CUDA extensions and no flash-attn.

### 1.4 Commands

#### Data (run once per dataset)

```bash
python3 scripts/build_dataset.py \
  --speech-dir <folder of clean speech> \
  --noise-dir  <folder of noise-only audio> \
  --out data/dataset/<name> \
  --split-by speaker \
  --train-sequences 1000 --val-sequences 100
```

Small public example (downloads CMU Arctic speech and makes synthetic noise):

```bash
python3 scripts/download_small_dataset.py --root .
python3 scripts/build_dataset.py \
  --speech-dir data/raw/online/speech --noise-dir data/raw/online/noise \
  --out data/dataset/online_v1 --train-sequences 1000 --val-sequences 100
```

#### Training

```bash
python3 scripts/train.py \
  --dataset data/dataset/<name> \
  --output runs/<run name> \
  --gpus all \
  --epochs 15 --batch-size 8 --lr 1e-4 \
  --val-metrics pesq,stoi,si_sdr \
  --select-metric pesq --top-n 3 --last-n 2
```

Smoke test (1 epoch):

```bash
python3 scripts/train.py --dataset data/dataset/online_v1 --output runs/smoke \
  --gpus 0,1 --epochs 1 --val-metrics pesq --val-max-files 4
```

Resume (the output folder must already exist, and `--epochs` is the number of the last epoch):

```bash
python3 scripts/train.py --dataset data/dataset/<name> --output runs/<run name> \
  --resume runs/<run name>/checkpoints/last.pth --epochs 30
```

Before training starts, `train.py` prints every parameter it will use and writes the same block to `runs/<name>/run_params.txt`.

#### Evaluation (held-out test pairs, trained model against the pretrained one)

```bash
T=data/dataset/<name>/test/mixes

python3 scripts/infer.py --model runs/<run name>/checkpoints/best.pth \
  --input $T/noisy --clean-dir $T/clean \
  --metrics pesq,stoi,si_sdr,fwsegsnr --plots \
  --output outputs/test_trained

python3 scripts/infer.py --model pretrained \
  --input $T/noisy --clean-dir $T/clean \
  --metrics pesq,stoi,si_sdr,fwsegsnr --plots \
  --output outputs/test_pretrained
```

Each run prints the mean of every metric (denoised and noisy input), writes per-file rows to `<output>/inference.csv`, and with `--plots` writes `<output>/analysis/inference_report.html`.
Score one file by hand:

```bash
python3 scripts/evaluate.py --clean clean.wav --noisy noisy.wav --enhanced denoised.wav --metrics pesq,stoi,si_sdr,fwsegsnr
```

#### Inference

```bash
# one file
python3 scripts/infer.py --model runs/<run name>/checkpoints/best.pth --input noisy.wav --output denoised.wav
# a folder (any format, any sample rate, mono or stereo)
python3 scripts/infer.py --model runs/<run name>/checkpoints/best.pth --input <folder> --output outputs/<name>
# the released model, for comparison
python3 scripts/infer.py --model pretrained --input <folder> --output outputs/<name>_pretrained
```

Output is 48 kHz mono WAV (add `--keep-input-rate` to write each file at its input rate).

Inference does not read `features/`, `pcm/`, `manifest.csv`, or `mixes.csv`. It reads a noisy folder and a clean folder with the same file names. Section 2.5 is that layout.

---

## 2. Data

### 2.0 Download, then build

`scripts/download_small_dataset.py` writes wavs. It does not split train, val, and test, and it does not write features. `scripts/build_dataset.py` does not look the download up. You pass the two folders it wrote.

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
| `--noise-count` | 25 | how many noise clips to cut from the Xiph synthetic noise file |
| `--noise-seconds` | 15 | length of each noise clip. Longer clips means fewer of them fit |

```text
data/downloads/                 cached archives, reused on the next run
data/raw/online/speech/         clean wavs. This is --speech-dir
data/raw/online/noise/          noise wavs. This is --noise-dir
```

Your own recordings skip the download. Put clean speech in one folder and noise in another and pass those folders as `--speech-dir` and `--noise-dir`.

`--val-ratio` and `--test-ratio` are fractions from 0 to 1. `0.15` is 15% of the files. They are not percentages and not file counts. `--test-ratio 100` does not mean 100 files: the build treats it as 100 times the files and stops. `--test-ratio 1` also stops, because train must keep at least one speech file and one noise file.

**Train and val only.** Pass `--test-ratio 0`. The files that would have gone to test stay in train. `features/train.f32`, `features/val.f32`, and `val/mixes/` are still written. `test/mixes/` is not. Empty `test/speech/` and `test/noise/` folders are created. There is no held-out test set, so the number you report is the val pairs, and those pairs are also the ones that pick `best.pth`. With 300 speech files and 100 noise files that is 255 / 45 speech and 85 / 15 noise (train / val).

**Mostly test, no training features.** A test-only dataset is not a setting. Turn validation off, put 99% of the files in test, and skip the feature dump:

```bash
python3 scripts/build_dataset.py \
  --speech-dir data/raw/online/speech \
  --noise-dir  data/raw/online/noise \
  --out data/dataset/online_300_test \
  --val-ratio 0 --test-ratio 0.99 \
  --skip-features \
  --jobs 8
```

With 300 speech files and 100 noise files that leaves 3 speech files and 1 noise file in train, nothing in val, and 297 speech files with 99 noise files in test (1,188 pairs at 0, 5, 10, and 15 dB). No `train.f32` and no `val.f32`. The leftover train files are not in the test set.

**What training reads.** `train.py --dataset <folder>` uses `features/train.f32`, `features/val.f32`, and `val/mixes.csv`. It does not read `data/raw/` and it does not read `test/`.

### 2.1 Input format

Two folders of audio files. No labels or annotation files.

| Input | Content | Required |
| --- | --- | --- |
| `--speech-dir` (repeatable) | clean speech only, no background noise | yes |
| `--noise-dir` (repeatable) | noise only, no speech | yes |
| `--fg-noise-dir` (repeatable) | short transient sounds (claps, keyboard, door), mixed on top of the background noise. Used for training only | no |
| `--rir-list` | text file with one room-impulse-response file path per line, for reverberation | no |

Accepted files: `.wav .flac .mp3 .ogg .m4a .aac .opus .webm .wma`, found in sub-folders too, any sample rate and channel count (everything is converted to 48 kHz mono 16-bit).
Raw PCM (`.sw`, `.raw`) is not read. Convert it first with `ffmpeg -f s16le -ar 48000 -ac 1 -i in.sw out.wav`.

Example layout for speech (any folder names; the Telugu set has this shape):

```text
Telugu_clean/
  female/tef_01033_00007107192.wav        speaker tef_01033
  male/tem_00682_00520512236.wav          speaker tem_00682
noise/
  DKITCHEN.wav, TMETRO.wav, ...
```

### 2.2 What `build_dataset.py` writes

```text
data/dataset/<name>/
  manifest.csv                every source file with its split
  dataset.json                counts, durations, arguments, feature sizes
  train/ val/ test/           {speech,noise}/<name>.wav   copies of the split files (48 kHz mono)
  pcm/                        raw 48 kHz 16-bit PCM per split (input of dump_features)
  val/mixes/{clean,noisy}/    clean/noisy wav pairs with the same file name, plus val/mixes.csv
  test/mixes/{clean,noisy}/   same for test, plus test/mixes.csv
  features/train.f32          training features
  features/val.f32            validation features (for val_loss)
```

Feature format: little-endian float32, 98 values per 10 ms frame = 65 input features + 32 target band gains + 1 VAD label. One training item is 2,000 frames (20 s). `train.f32` size = sequences x 2000 x 98 x 4 bytes (1,000 sequences = 784 MB).

One example record of each table:

`manifest.csv` (columns `kind,split,name,speaker,file,source,duration_s`):

```text
speech,train,tem_00682_01537231382,tem_00682,train/speech/tem_00682_01537231382.wav,/path/SAMPLE_prepared/clean/tem_00682_01537231382.wav,11.947
```

`val/mixes.csv` (columns `id,clean,noisy,snr_db,speech_source,noise_source,duration_s`):

```text
tem_00682_00520512236__65808__3bagbrew__talking-traffic-lights2__snr5,mixes/clean/<id>.wav,mixes/noisy/<id>.wav,5.0,/path/clean/tem_00682_00520512236.wav,/path/noise/65808__3bagbrew__talking-traffic-lights2.wav,12.288
```

### 2.3 Preprocessing that must run before training

`scripts/build_dataset.py` is required. It splits the files, converts them, builds the clean/noisy pairs and runs the compiled `rnnoise/dump_features`, which randomly mixes speech and noise (random windows, levels and SNR, optional reverberation) into the training features.
`--train-sequences` is how many 20 s mixtures to make. It is independent of the number of files. The mixtures are random, so more sequences give more combinations but not new speakers or noise types.

### 2.4 Splits

| Part | How |
| --- | --- |
| Speech, `--split-by file` (default) | files are sorted, shuffled with `--seed` (default 1234), then cut by `--val-ratio` (0.15) and `--test-ratio` (0.15); the rest is train. A file is never cut |
| Speech, `--split-by speaker` | whole speakers go to one split. The speaker is read from names like `tef_01033_00007107192.wav` (`tef_01033`). Each group (the letters before the first number, for example `tef` and `tem`) is split on its own, so val and test get both. A name that does not match this pattern counts as its own speaker, i.e. the file split |
| Noise | always split by file, shuffled with `--seed + 1`. Foreground noise is train only |
| Validation and test pairs | each val and test speech file is mixed with a noise file of the same split at fixed SNRs `--mix-snrs` (default 0, 5, 10, 15 dB). The SNR is in the file name (`..__snr5.wav`) |
| What training uses | `train.f32` to learn; `val.f32` for `val_loss`; the val pairs for the quality metrics that rank checkpoints. The **test split is never touched by `train.py`**; it is only for the final evaluation |

Train always needs at least one speech file and one noise file. Val needs both when `--val-ratio` is above 0. Test can be empty (`--test-ratio 0`). With 3 or more files and a ratio above 0, that split gets at least one file. `build_dataset.py` stops when train would be empty.

### 2.5 Data folder inference needs

`infer.py` does not read `features/`, `pcm/`, `manifest.csv`, or `mixes.csv`. It reads audio files. The build already lays the test set out in the shape it expects:

```text
data/dataset/<name>/test/mixes/
  noisy/   the files to denoise. This is --input
  clean/   the matching reference, same file name. This is --clean-dir
```

```bash
DS=data/dataset/<name>
python3 scripts/infer.py --model runs/<run name>/checkpoints/best.pth \
  --input $DS/test/mixes/noisy --clean-dir $DS/test/mixes/clean \
  --output outputs/<name>_best --metrics pesq,stoi,si_sdr,fwsegsnr --plots
```

| Rule | What it means |
| --- | --- |
| `--input` is the noisy folder | every audio file directly in that folder is denoised. Sub-folders are skipped unless you pass `--recursive` |
| `--clean-dir` is the clean folder | a score is computed only when a clean file has the same name |
| Same names, not the CSV | `test/mixes.csv` is not read. The file name is the link between the two sides |
| One file is enough | `--input noisy.wav --output denoised.wav` denoises that file. Scores still need `--clean-dir` and `--metrics` |
| Accepted types | `.wav .flac .mp3 .ogg .m4a .aac .opus .webm .wma`, any sample rate, mono or stereo. The output is 48 kHz mono wav unless you pass `--keep-input-rate` |
| No clean file | the file is still denoised and written. PESQ, STOI, SI-SDR, and fwSegSNR are skipped. `dnsmos` still runs and writes `dnsmos_ovrl` |

Do not pass `--input test/mixes`. That folder holds `clean/` and `noisy/` as sub-folders, so without `--recursive` nothing is found, and with `--recursive` the clean files would be denoised too. Point `--input` at `test/mixes/noisy` and `--clean-dir` at `test/mixes/clean`.

The same shape works for a hand-made set. A build made with `--test-ratio 0` has no `test/mixes/`; score `val/mixes/noisy` against `val/mixes/clean` instead, and remember those pairs also picked the checkpoint.

---

## 3. Model and hardware

**Base models**

| `--init` | Weights | Source |
| --- | --- | --- |
| `pretrained` (default) | `rnnoise/models/rnnoise10Gb_15.pth` (the released RNNoise model) | downloaded by `./autogen.sh` from `media.xiph.org` |
| path to a `.pth` | any checkpoint written by this project (for example `runs/<name>/checkpoints/best.pth`) | local |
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
- **Minimum GPU memory:** **TODO(measure).** The network is small (2.9 M weights). The default batch of 16 sequences x 2,000 frames per GPU is estimated at about 2 GB, which is not measured yet (section 6).
- **Precision:** fp32 only. There is no autocast, bf16 or fp16 path.
- **Multi-GPU:** supported on one machine with PyTorch DistributedDataParallel (one process per GPU via `mp.spawn`, NCCL backend; gloo on CPU). Chosen with `--gpus` (`auto`, `all`, `0`, `0,1`, `cpu`). `--batch-size` is per GPU. Validation runs on the first GPU only. DeepSpeed and multi-node are not supported.
- **Tokens or credentials:** none are needed. Every download is public: `media.xiph.org` (pretrained weights), Zenodo (the DEMAND noise set, optional). Nothing must be put in the code or README.

---

## 4. Outputs and metrics

### 4.1 Files training writes

```text
runs/<name>/
  config.json                  all arguments, devices, environment, derived plan        (at start)
  run_params.txt               the parameter block printed before training              (at start)
  train_log.csv                one row per epoch                                        (each epoch)
  val_metrics_per_file.csv     one row per validation file and validated epoch          (each epoch)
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

### 4.2 Load the final model

A checkpoint is a normal upstream RNNoise `.pth`: `{"model_args", "model_kwargs", "state_dict", "epoch"}`.
This snippet was run against a checkpoint written in this format:

```python
import sys, torch
sys.path.insert(0, "rnnoise/torch/rnnoise")        # the upstream checkout
import rnnoise

ckpt = torch.load("runs/<name>/checkpoints/best.pth", map_location="cpu", weights_only=False)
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

### 5.1 `scripts/build_dataset.py` (data)

| Name | What it does | Default | Allowed values | Level / depends on |
| --- | --- | --- | --- | --- |
| `--speech-dir` | folder of clean speech (repeatable) | required | existing folder | Basic |
| `--noise-dir` | folder of noise-only audio (repeatable) | required | existing folder | Basic |
| `--out` | dataset folder to create | required | new folder (or use `--overwrite`) | Basic |
| `--split-by` | how speech is split | `file` | `file`, `speaker` | Basic |
| `--train-sequences` | number of 20 s training mixtures | 1000 | int >= 1 | Basic |
| `--val-sequences` | number of 20 s validation mixtures (0 = none) | 100 | int >= 0 | Basic |
| `--val-ratio` | share of files (or speakers) for validation | 0.15 | float 0 to <1 | Advanced |
| `--test-ratio` | share for test | 0.15 | float 0 to <1 (val + test < 1) | Advanced |
| `--seed` | split and mix seed | 1234 | int | Advanced |
| `--mix-snrs` | SNRs of the val/test pairs, dB | 0 5 10 15 | list of floats | Advanced |
| `--fg-noise-dir` | transient-noise folder (repeatable) | none | existing folder | Advanced |
| `--jobs` | parallel `dump_features` processes | min(8, CPU count) | int >= 1 | Expert |
| `--rir-list` | text file of room impulse response paths | none | file | Expert |
| `--skip-features` | only split, convert and make the pairs | off | flag | Expert |
| `--overwrite` | replace an existing `--out` folder | off | flag | Expert |
| `--rnnoise-dir` | upstream checkout | `./rnnoise` or `$RNNOISE` | folder | Expert |

### 5.2 `scripts/train.py` (training)

| Name | What it does | Default | Allowed values | Level / depends on |
| --- | --- | --- | --- | --- |
| `--dataset` | built dataset folder; sets the three paths below | none | folder from `build_dataset.py` | Basic |
| `--output` | run folder (must be new unless `--resume`) | required | path | Basic |
| `--init` | starting weights | `pretrained` | `pretrained`, a `.pth` path, `none` | Basic |
| `--epochs` | number of the last epoch | 10 | int >= 1 | Basic |
| `--batch-size` | sequences per GPU per step | 16 | int >= 1; **sequences / number of GPUs must be at least this** | Basic |
| `--lr` | starting learning rate | 1e-4 (fine-tune). Use 1e-3 with `--init none` | float > 0 | Basic |
| `--gpus` | devices | `auto` | `auto`, `all`, `cpu`, or list such as `0` or `0,1` | Basic |
| `--val-metrics` | audio metrics computed on the val pairs each validated epoch | `none` | `none`, `all`, or a list from `pesq,stoi,si_sdr,fwsegsnr,dnsmos` | Basic. `dnsmos` also needs the ONNX file below |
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
| `--sequence-length` | frames per training item | 2000 | int >= 1 | Expert |
| `--cond-size`, `--gru-size` | network widths | from `--init` (128, 384) | int | Expert; change only with `--init none` |
| `--train-features`, `--val-features`, `--val-mixes` | explicit file paths instead of `--dataset` | derived from `--dataset` | files | Expert |
| `--rnnoise-dir` | upstream checkout | `./rnnoise` or `$RNNOISE` | folder | Expert |

### 5.3 `scripts/infer.py` (evaluation and inference)

| Name | What it does | Default | Allowed values | Level / depends on |
| --- | --- | --- | --- | --- |
| `--model` | model to use | required | `pretrained`, a `.pth` path, or a folder with `rnnoise_data.c/.h` | Basic |
| `--input` | one audio file or a folder | required | path | Basic |
| `--output` | output folder (or `.wav` path for one file) | required | path | Basic |
| `--clean-dir` | clean references with the same file names | none | folder | Basic; needed for pesq, stoi, si_sdr, fwsegsnr. Not needed for `dnsmos` |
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

---

## 6. Tests to run after integration

### 6.1 Smoke test

Small public sample dataset (needs network). Time: building 1,000 training sequences took about 40 s with 8 processes (100 sequences took 3.9 s); training is a few seconds per epoch plus about 10 s per validation, so the whole smoke test takes a few minutes.

```bash
python3 scripts/download_small_dataset.py --root .
python3 scripts/build_dataset.py --speech-dir data/raw/online/speech --noise-dir data/raw/online/noise \
  --out data/dataset/online_v1 --train-sequences 1000 --val-sequences 100
python3 scripts/train.py --dataset data/dataset/online_v1 --output runs/smoke \
  --gpus 0,1 --epochs 1 --val-metrics pesq --val-max-files 4
```

Pass when all of these hold:
- The dataset build prints `dataset ready` and `features/train.f32` is exactly 784,000,000 bytes (1,000 sequences x 2000 x 98 x 4) and `features/val.f32` is 78,400,000 bytes.
- Training prints the parameter block, validates epoch 0 (the pretrained model) and then epoch 1, and ends with `done. run folder: ...`.
- `runs/smoke/` has `checkpoints/best.pth`, `checkpoints/last.pth`, `train_log.csv`, `top_n.csv`, `config.json`, `run_params.txt` and `analysis/train_report.html`.
- After 1 epoch `val_loss` is expected to be below the epoch-0 `val_loss`, and `pesq` at least the epoch-0 value minus 0.1.

Values seen on this data (2 x L4):
- Example output shown in README section 9.1 (`online_v1`, batch 16, 2 GPUs): epoch 0 `val_loss` 0.1687 and PESQ 2.58; epoch 1 `train_loss` 0.0874, `val_loss` 0.1188, PESQ 2.64. Treat it as the expected size of the numbers, not as an exact target (a few val pairs, random mixes, GPU non-determinism); allow a margin of 0.1 PESQ.
- 30 epochs on the same dataset: `train_loss` 0.050 at the end, `val_loss` flat at about 0.082 to 0.083, PESQ peaking near epoch 8 to 9 at about 2.57. This is the expected shape: early plateau, because the data set is small.

A second, even smaller check was run during development with 5 speech and 8 noise files, `--train-sequences 100 --val-sequences 20`, `--epochs 15 --batch-size 8`, 2 x L4: 6 steps per epoch, end-of-run `val_loss` 0.089, PESQ 2.34, STOI 0.915, SI-SDR 12.4 dB (SI-SDRi 4.9 dB) on 4 val pairs.

### 6.2 Cases that must work

| Case | How |
| --- | --- |
| Fine-tune the pretrained model | `--init pretrained` (default), `--lr 1e-4` |
| Train from random weights | `--init none --lr 1e-3` |
| Continue from an earlier run's weights | `--init runs/<name>/checkpoints/best.pth` |
| Sparsity options | `--sparsity keep`, `schedule`, `none` |
| 1 GPU | `--gpus 0` |
| Multi-GPU (DDP) | `--gpus 0,1` or `--gpus all` |
| CPU | `--gpus cpu` (tiny dataset only) |
| Resume from a checkpoint | `--resume runs/<name>/checkpoints/last.pth --epochs <larger number>` and also from a file in `checkpoints/last_n/` |
| Top-N and last-N checkpoints | `--top-n 3 --last-n 2`; check `top_n.csv` and `checkpoints/last_n/` |
| Early stopping | `--patience 2`: training stops after 2 validated epochs without a new best, the log prints `early stop after epoch E` and `stopped early at epoch E of N` |
| Speaker-aware split | `build_dataset.py --split-by speaker`; the log shows speakers per split and `manifest.csv` has one split per speaker |
| Evaluate a trained model | the evaluation commands in section 1.4; compare with `--model pretrained` |
| Load the final model and predict | the Python snippet in section 4.2, and `infer.py --model best.pth` on one file |
| Reports | `analysis/train_report.html` is written after training; `inference_report.html` with `--plots` |

LoRA and other fine-tuning methods do not apply: the whole network (2.9 M weights) is always trained.

### 6.3 Reference run

| Item | Value |
| --- | --- |
| Config | `online_v1` or a 5 + 8 file set, 100 to 1,000 training sequences, `--batch-size 8` to 16, 2 x L4, fp32 |
| Training speed | about 6.7 steps per second (batch 8 per GPU on 2 x L4, 6 steps per epoch, 100 sequences) |
| Validation cost | every validated epoch exports and compiles a denoiser (about 10 s) and scores all val pairs, so validation takes longer than the training steps on a small dataset |
| GPU memory | **TODO(measure)** |
| Total time for a stated config | **TODO(measure)** |

### 6.4 Known limits

- `--batch-size` x number of GPUs must not exceed the number of training sequences, otherwise there are 0 steps per epoch and training stops (`train.py` prints a warning first). Lower `--batch-size` or build more sequences.
- `--output` must be a new folder unless `--resume` is given.
- `--val-metrics` needs clean/noisy pairs (`val/mixes.csv`); `--select-metric` must be one of the requested metrics.
- Audio is always 48 kHz mono 16-bit inside the model. Input of any rate is converted; a lower-rate source has no content above its own limit.
- Needs Python 3.10 to 3.11 and `numpy<2`.
- `torch==2.5.1` with CUDA 12.1 does not support compute capability 10.0 or 12.0 (B200, RTX PRO 6000).
- The speaker split reads speakers only from names like `tef_01033_<number>.wav`; other names fall back to a split by file.
- Raw PCM input is not read by `build_dataset.py`; convert it to WAV first.
- Validation and inference compile C code with `gcc` at first use of a checkpoint (about 10 s each).
- Fine-tuning on very few speakers or a few noise types overfits early. The report's "Findings" section points this out.
- Checkpoints are saved as pickled dictionaries; `torch.load(..., weights_only=False)` is required with newer PyTorch versions.

### 6.5 Still to be measured

Two values above are not measured yet. They can be filled in from one real run:

```bash
# in a second terminal while train.py runs: peak GPU memory per GPU
nvidia-smi --query-gpu=index,name,memory.used --format=csv -l 5
# total time: the "[epoch N]" lines and the epoch_seconds and val_seconds columns of train_log.csv
column -s, -t < runs/<run name>/train_log.csv | less -S
```

Record the GPU model, `--batch-size`, `--gpus`, number of sequences, and the peak `memory.used` and the total time for the run.
