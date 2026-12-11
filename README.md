# RNNoise: train, test, and run on public and local audio
Clone the repo **https://gitlab.xiph.org/xiph/rnnoise**

A complete, from-scratch guide to the [Xiph RNNoise](https://gitlab.xiph.org/xiph/rnnoise) speech denoiser: set up a new machine, download a small online dataset or use your own recordings, build a train/validation/test dataset, train on one or more GPUs with validation metrics and top-N checkpoints, test the trained checkpoint against the pretrained model, and denoise single files or whole folders.

## Contents

| # | Section | What you will find there |
| --- | --- | --- |
| 1 | [Overview](#1-overview) | What RNNoise is, which parts come from Xiph, what the scripts in this repo add |
| 2 | [Requirements](#2-requirements) | Hardware, OS, Python, system packages, `requirements.txt` |
| 3 | [Setup on a new machine](#3-setup-on-a-new-machine) | Clone, build upstream RNNoise, install Python packages, sanity checks, updating later |
| 4 | [Folder structure](#4-folder-structure) | Every folder and file, who creates it, and what is in it |
| 5 | [Scripts at a glance](#5-scripts-at-a-glance) | The scripts, their order, and the helper modules |
| 6 | [Online dataset](#6-online-dataset) | Links, what is downloaded, archive structure, how clips are cut, resulting folders |
| 7 | [Local dataset](#7-local-dataset) | How to sort and place your own files, supported formats, how they are converted |
| 8 | [Building the dataset](#8-building-the-dataset) | `build_dataset.py`: what it does step by step, arguments, outputs, the train/val/test split, train+val only, and a mostly-test build |
| 9 | [Training](#9-training) | `train.py`: command, how it works, GPU selection, validation, top-N, outputs, all arguments |
| 10 | [Hyperparameters](#10-hyperparameters) | Each hyperparameter, what it does, default, when to change it, and where to change it in the code |
| 11 | [Testing a trained checkpoint](#11-testing-a-trained-checkpoint) | Ranking, held-out test set, trained vs. pretrained, your own recordings |
| 12 | [Inference](#12-inference) | `infer.py`: pretrained or trained model, the noisy/clean folder it needs, single file or folder, arguments, output CSV |
| 13 | [Metrics](#13-metrics) | Each metric in short and in detail, higher or lower is better, where it is used, where it is coded |
| 14 | [Resume and continue training](#14-resume-and-continue-training) | `--resume`, starting a new run from an old checkpoint |
| 15 | [Upstream trainer only](#15-upstream-trainer-only) | Training with Xiph's `train_rnnoise.py` as-is |
| 16 | [Troubleshooting](#16-troubleshooting) | Errors and fixes |

The short version of the whole workflow, run from the project folder:

```bash
python3 scripts/infer.py --model pretrained --input audio_sample --output outputs/audio_sample_pretrained   # baseline
python3 scripts/download_small_dataset.py --root .                                                           # data
python3 scripts/build_dataset.py --speech-dir data/raw/online/speech --noise-dir data/raw/online/noise \
  --out data/dataset/online_v1 --train-sequences 1000 --val-sequences 100                                     # dataset
python3 scripts/train.py --dataset data/dataset/online_v1 --output runs/online_v1_ft --gpus 0,1 \
  --epochs 10 --batch-size 16 --val-metrics pesq,stoi,si_sdr,fwsegsnr --select-metric pesq --top-n 3          # train
python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth \
  --input data/dataset/online_v1/test/mixes/noisy --clean-dir data/dataset/online_v1/test/mixes/clean \
  --output outputs/test_best --metrics pesq,stoi,si_sdr,fwsegsnr                                              # test
```

---

## 1. Overview

### 1.1 What RNNoise is

RNNoise is a real-time speech denoiser that combines classic signal processing with a small recurrent neural network.

- Audio is processed at **48 kHz** in **10 ms frames** (480 samples).
- For each frame, C code computes **65 features**: energies in 32 frequency bands, pitch information, and their changes over time.
- The network predicts **32 band gains** (0 = remove this band, 1 = keep it) and a **voice-activity probability**.
- C code multiplies each frequency band of the frame by its gain and rebuilds the audio.

The network is two 1-D convolutions (65 → 128 → 384 channels) and three GRU layers of 384 units, about 2.9 million weights. The released GRU weights are about two-thirds zeros (sparse), which keeps the C model fast.

A `.pth` checkpoint holds only the network weights. To denoise audio it must be exported to C (`rnnoise_data.c`) and compiled together with the signal-processing code. The scripts here do that automatically for every checkpoint you use.

Paper: J.-M. Valin, [A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement](https://arxiv.org/pdf/1709.08243.pdf), 2018.

### 1.2 What comes from Xiph, and what this repo adds

There is only one denoising model, and it is Xiph's. Nothing here replaces it.

| Piece | Comes from (inside the upstream `rnnoise/` checkout) |
| --- | --- |
| Network definition | `torch/rnnoise/rnnoise.py`, class `RNNoise` |
| Loss | Same formula as `torch/rnnoise/train_rnnoise.py` |
| Optimizer, learning-rate schedule | Same as `train_rnnoise.py` (AdamW, `lr / (1 + lr_decay * step)`) |
| Training-feature generator | The `dump_features` program |
| Pretrained weights | `models/rnnoise10Gb_15.pth` and `rnnoise_data-<hash>.tar.gz`, downloaded by `./autogen.sh` |
| Export to C | `torch/rnnoise/dump_rnnoise_weights.py --quantize` |
| Denoising | The C library in `src/` |

What this repo adds, because the upstream trainer does not have it:

- an online-data downloader and a dataset builder with a file-level train/validation/test split
- training on any chosen set of GPUs
- optional validation metrics (PESQ, STOI, SI-SDR, fwSegSNR, DNSMOS overall) every epoch
- top-N checkpoint selection and a `best.pth`
- CSV logs per epoch and per audio file
- an inference script for one file or a folder, with the pretrained model or any checkpoint
- a metrics CSV

---

## 2. Requirements

| Item | Needed | Notes |
| --- | --- | --- |
| OS | Linux (tested on Ubuntu) | macOS works for inference and CPU training. Windows: use WSL2 |
| GPU | Optional | NVIDIA GPU with CUDA 12.x driver for fast training. CPU works but is much slower |
| Disk | About 2 GB for the online example | Each 1,000 training sequences is 784 MB |
| Python | 3.10 | `numpy==1.24.3` has wheels for Python 3.8 to 3.11 only. On 3.12, use `numpy<2` (1.26) instead |
| C compiler | gcc | Builds upstream RNNoise and one denoiser per checkpoint |
| Build tools | autoconf, automake, libtool, pkg-config, make | For `./autogen.sh` and `./configure` in upstream RNNoise |
| ffmpeg, ffprobe | Yes | Reads and writes every audio format and resamples |
| python3-dev | Yes | Needed to compile the `pesq` package |
| git, wget | Yes | Cloning and downloading |

Python packages, pinned in `requirements.txt`:

| Package | Version | Used by |
| --- | --- | --- |
| `torch` | 2.5.1 (CUDA 12.1 build on Linux) | Training, checkpoint export |
| `tqdm` | 4.70.1 | Progress bars in training |
| `numpy` | 1.24.3 | Everything. Must stay below 2.0 for `pesq` |
| `scipy` | 1.14.1 | Resampling and STFT for metrics |
| `pesq` | 0.0.4 | PESQ metric |
| `pystoi` | 0.4.1 | STOI metric |
| `onnxruntime` | optional | DNSMOS only. Commented out in `requirements.txt`. Section 3.5 |

TensorFlow and Keras are not needed. They belong to the old 2018 RNNoise training code, which this guide does not use.

---

## 3. Setup on a new machine

Every step below works on a fresh machine. Replace `~/rnnoise_train` with any folder you like. On the shared GPU VM the folder is `/shared/ajay/rnnoise_train`.

### 3.1 System packages

```bash
sudo apt-get update
sudo apt-get install -y git wget build-essential autoconf automake libtool pkg-config ffmpeg python3-dev python3-pip python3-venv
```

On macOS: `brew install git wget autoconf automake libtool pkg-config ffmpeg`.

### 3.2 Get this repository

```bash
git clone -b cursor/rnnoise-train-infer-guide-7d71 https://origin.cursor.com/git/qwen-ft-unified/RNN.git ~/rnnoise_train
cd ~/rnnoise_train
```

If the folder is on a shared drive owned by someone else and git reports `dubious ownership`, run `git config --global --add safe.directory ~/rnnoise_train`, using the absolute path.

### 3.3 Get and build upstream RNNoise inside it

```bash
cd ~/rnnoise_train
git clone https://gitlab.xiph.org/xiph/rnnoise.git rnnoise
cd rnnoise
git checkout 70f1d256acd4b34a572f999a05c87bf00b67730d   # the upstream version these scripts were tested with
./autogen.sh                  # also downloads the released weights (about 80 MB)
./configure
make -j"$(nproc)"
cd ..
```

Check the build:

```bash
ls rnnoise/dump_features rnnoise/examples/rnnoise_demo rnnoise/models/rnnoise10Gb_15.pth rnnoise/rnnoise_data-*.tar.gz
```

All four must exist. They are the feature generator, the stock demo, the pretrained PyTorch checkpoint, and the pretrained C weights.

### 3.4 Python environment

With conda:

```bash
conda create -n rnnoise python=3.10 -y
conda activate rnnoise
python3 -m pip install -r requirements.txt
```

Or with venv:

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

### 3.5 Optional: DNSMOS model

Only for the `dnsmos` metric. It is not used for training or denoising. The logged score is the overall one, `dnsmos_ovrl`. PESQ, STOI, SI-SDR, and fwSegSNR do not need this file.

```bash
python3 -m pip install onnxruntime==1.19.2
mkdir -p models/dnsmos
wget -O models/dnsmos/sig_bak_ovr.onnx \
  https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx
```

### 3.6 Sanity checks

```bash
python3 scripts/evaluate.py --self-test                                    # ends with "self-test passed"
python3 -c "import torch; print(torch.__version__, torch.cuda.device_count(), 'GPU(s)')"
ffmpeg -version | head -1
```

### 3.7 Your recordings

Put any noisy recordings you want to denoise into `audio_sample/` (any format, any sample rate), then run the pretrained baseline:

```bash
mkdir -p audio_sample        # copy your files in
python3 scripts/infer.py --model pretrained --input audio_sample --output outputs/audio_sample_pretrained
```

### 3.8 Updating later

```bash
cd ~/rnnoise_train && git pull
```

`git pull` updates only the scripts, `README.md`, and `requirements.txt`. Your data, runs, outputs, and the `rnnoise/` checkout are gitignored and never touched.

All commands in this guide run from the project folder (`~/rnnoise_train`), never from inside `rnnoise/`.

---

## 4. Folder structure

```text
rnnoise_train/                                 project folder (this repository)
  README.md                                    this guide
  requirements.txt                             Python packages
  scripts/
    download_small_dataset.py                  download the online starter set              (section 6)
    build_dataset.py                           split + convert + features + test pairs      (section 8)
    train.py                                   training                                     (section 9)
    infer.py                                   denoise one file or a folder, write a CSV    (section 12)
    evaluate.py                                score one file triple; --self-test           (section 13)
    plot_run.py                                train_report.html to analyse a training run  (section 9.8)
    plot_inference.py                          inference_report.html, and run comparisons   (section 12.8)
    rnnoise_tools.py                           helper: audio I/O, export, compile, denoise
    rnnoise_metrics.py                         helper: PESQ, STOI, SI-SDR, fwSegSNR, DNSMOS
    prepare_pcm.py, make_test_mix.py           optional manual utilities (not used by the steps)

  models/dnsmos/sig_bak_ovr.onnx               optional DNSMOS model                        (section 3.5)

  rnnoise/                                     upstream Xiph checkout, built                (section 3.3)
  audio_sample/                                your noisy recordings                        (you)

  data/
    downloads/                                 cached downloads                             (download script)
      cmu_us_slt_arctic-0.95-release.tar.bz2
      arctic/cmu_us_slt_arctic/wav/*.wav         extracted archive
      synthetic_noise.sw
    raw/                                       unsplit source audio
      online/speech/arctic_a0001.wav ...         30 clean speech clips                      (download script)
      online/noise/synthetic_000.wav ...         25 noise clips                             (download script)
      local/speech/                              your clean speech                          (you)
      local/noise/                               your noise-only recordings                 (you)
      local/fg_noise/                            optional short transients                  (you)
    dataset/<name>/                            one built dataset                            (build_dataset.py, 8.3)

  runs/<name>/                                 one training run                             (train.py, 9.5)
  outputs/<name>/                              denoised audio + inference.csv               (infer.py, 12)
  .cache/                                      compiled denoisers, safe to delete           (infer.py, train.py)
```

`data/`, `runs/`, `outputs/`, `models/`, `.cache/`, `rnnoise/`, `audio_sample*/`, and all `.wav`, `.pth`, `.f32`, `.pcm`, `.onnx` files are in `.gitignore`.

---

## 5. Scripts at a glance

| Order | Script | Input | Output |
| --- | --- | --- | --- |
| 1 | `download_small_dataset.py` | internet | `data/raw/online/{speech,noise}/` |
| 2 | `build_dataset.py` | speech and noise folders | `data/dataset/<name>/` (split, features, test pairs) |
| 3 | `train.py` | a built dataset | `runs/<name>/` (checkpoints, logs) |
| 4 | `infer.py` | a model + a file or folder | `outputs/<name>/` (denoised wavs, `inference.csv`) |
| - | `evaluate.py` | one clean, noisy, denoised triple | printed scores, optional JSON |
| - | `plot_run.py` | a run folder from `train.py` | `runs/<name>/analysis/train_report.html` (one file, plots embedded) |
| - | `plot_inference.py` | an `infer.py` output folder, or two of them | `<output>/analysis/inference_report.html` with `infer.py --plots`, or `compare_report.html` with `--compare` (section 12.8) |

Every script prints its full argument list with `python3 scripts/<script>.py --help`.

Helper modules (imported by the scripts, not run directly):

| Module | Contents |
| --- | --- |
| `rnnoise_tools.py` | Paths and constants (48 kHz, 480-sample frames), ffmpeg audio loading and saving, pretrained weight lookup, checkpoint export, compiling one denoiser per model (cached in `.cache/`), running a denoiser on audio |
| `rnnoise_metrics.py` | The metric implementations, the list of metric names, resampling to 16 kHz, `score()` which runs any subset of metrics |

---

## 6. Online dataset

### 6.1 Sources and links

| Kind | Name | Link | Size | Format | License |
| --- | --- | --- | --- | --- | --- |
| Clean speech | CMU US SLT Arctic 0.95 | http://www.festvox.org/cmu_arctic/cmu_arctic/packed/cmu_us_slt_arctic-0.95-release.tar.bz2 | 114 MB | 1,132 wav, 16 kHz, mono, one US-English female speaker | Free for any use, including commercial |
| Noise | Xiph RNNoise synthetic noise | https://media.xiph.org/rnnoise/data/synthetic_noise.sw | 38 MB | 400 s of raw headerless PCM: 48 kHz, mono, 16-bit little-endian | Xiph training data |

Project pages: [CMU Arctic](http://www.festvox.org/cmu_arctic/) and [Xiph RNNoise data](https://media.xiph.org/rnnoise/data/).

### 6.2 Download

```bash
python3 scripts/download_small_dataset.py --root .
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--root` | required | The project folder (`.` when you are in it) |
| `--speech-count` | 30 | How many Arctic utterances to keep (max 1,132) |
| `--noise-count` | 25 | How many noise clips to cut |
| `--noise-seconds` | 15 | Length of each noise clip in seconds (`count × seconds` must be at most 400) |

### 6.3 What the script does

1. Downloads both files into `data/downloads/`. If a file is already there it is reused, so re-running costs nothing.
2. Extracts the Arctic archive into `data/downloads/arctic/`. Its structure:

   ```text
   cmu_us_slt_arctic/
     wav/arctic_a0001.wav ... arctic_a0593.wav, arctic_b0001.wav ... arctic_b0539.wav   (1,132 utterances, 1-4 s each)
     etc/  lab/  f0/  lpc/  festival/ ...                                                  (labels and voice-building files, unused)
   ```

3. Copies the first `--speech-count` utterances in name order (`arctic_a0001.wav` ... `arctic_a0030.wav`, about 90 s total) to `data/raw/online/speech/`.
4. Reads `synthetic_noise.sw` as raw 16-bit samples. It cuts `--noise-count` consecutive chunks of `--noise-seconds` from the start of the file and writes each as a 48 kHz wav to `data/raw/online/noise/synthetic_000.wav` ... `synthetic_024.wav`.
5. Prints the file counts and total seconds.

The clips are not split here. `build_dataset.py` does the split (section 8).

### 6.4 Result

```text
data/raw/online/
  speech/  arctic_a0001.wav ... arctic_a0030.wav        30 files, 16 kHz, about 90 s
  noise/   synthetic_000.wav ... synthetic_024.wav      25 files, 48 kHz, 15 s each
```

This is enough to test the whole pipeline. It is far too little to beat the released model, which was trained on hundreds of hours. For larger public data see https://media.xiph.org/rnnoise/data/ and the upstream `datasets.txt`.

---

## 7. Local dataset

### 7.1 Sort your files by content

Training needs **clean speech** (the target) and **noise without speech** (mixed onto it). Put each file where it belongs:

| A file that contains | Put it in | Used as |
| --- | --- | --- |
| Speech only, recorded quietly, no background noise | `data/raw/local/speech/` | Training target, and clean side of val/test pairs |
| Noise only, no voices (fan, traffic, room, babble, machinery) | `data/raw/local/noise/` | Mixed onto speech for training, val, and test |
| Short transient sounds (keyboard, clicks, door, dishes), optional | `data/raw/local/fg_noise/` | Extra foreground noise, training only |
| Speech and noise mixed together (a normal noisy recording) | `audio_sample/` | Only for inference and listening. **Not** for training |

A noisy recording cannot be a training target. The model learns to output exactly what the "clean" files sound like, so noisy targets teach it to keep the noise.

If you only have noise recordings, that is still useful: combine your noise with the online clean speech (section 7.4). That teaches the model your noise, which is usually what matters most.

### 7.2 Required structure

```text
data/raw/local/
  speech/          at least 1 file (3 or more to get train, val, and test)
    talk_01.wav
    talk_02.flac
    sub_folder/talk_03.mp3      sub-folders are allowed
  noise/           at least 1 file (3 or more to get train, val, and test)
    office_fan.wav
    street.m4a
  fg_noise/        optional
    keyboard.wav
```

The folder names are only a convention. Any folder can be passed to `--speech-dir` and `--noise-dir`.

### 7.3 Formats and conversion

No manual conversion is needed. `build_dataset.py` converts everything itself:

| Input | Accepted |
| --- | --- |
| Formats | `.wav .flac .mp3 .ogg .m4a .aac .opus .webm .wma` (anything ffmpeg decodes) |
| Sample rate | Any. Converted to 48 kHz |
| Channels | Mono or stereo. Stereo is averaged to mono |
| Length | Any. Longer files help more. Splits shorter than 21 s in total are repeated to 21 s |

Internally each file is decoded by `rnnoise_tools.load_audio()`: `ffmpeg -ac 1 -ar 48000 -f s16le`, then scaled to floats in [-1, 1].

`scripts/prepare_pcm.py` is an optional utility that does the same conversion and concatenation by hand (folder → one raw 48 kHz PCM file) if you ever want to call `rnnoise/dump_features` yourself. The normal workflow does not need it.

### 7.4 Build a dataset from local data

```bash
# local data only
python3 scripts/build_dataset.py \
  --speech-dir data/raw/local/speech --noise-dir data/raw/local/noise \
  --out data/dataset/local_v1 --train-sequences 1000 --val-sequences 100

# local + online combined (repeat the flags; all files are pooled, then split)
python3 scripts/build_dataset.py \
  --speech-dir data/raw/online/speech --speech-dir data/raw/local/speech \
  --noise-dir  data/raw/online/noise  --noise-dir  data/raw/local/noise \
  --fg-noise-dir data/raw/local/fg_noise \
  --out data/dataset/online_local_v1 --train-sequences 2000 --val-sequences 200

# your noise + online clean speech
python3 scripts/build_dataset.py \
  --speech-dir data/raw/online/speech --noise-dir data/raw/local/noise \
  --out data/dataset/online_speech_local_noise_v1 --train-sequences 1000 --val-sequences 100
```

Then train and test exactly as in sections 9 and 11 with the new dataset folder. To build on your earlier training, add `--init runs/online_v1_ft/checkpoints/best.pth`.

With only 10 local files, 15% validation and 15% test is one or two files each. That is enough to get numbers, but expect them to vary a lot.

---

## 8. Building the dataset

### 8.1 Command

```bash
python3 scripts/build_dataset.py \
  --speech-dir data/raw/online/speech \
  --noise-dir  data/raw/online/noise \
  --out data/dataset/online_v1 \
  --train-sequences 1000 --val-sequences 100
```

It ends with `dataset ready: .../data/dataset/online_v1`. Do not start training before that line appears. For 1,000 sequences, expect a few minutes.

### 8.2 What it does, step by step

1. **Collect.** Lists every audio file under each `--speech-dir`, `--noise-dir`, and `--fg-noise-dir`, including sub-folders.
2. **Split by file.** Sorts the speech files and shuffles them with `--seed`. The first part goes to train, the next `--val-ratio` to val, and the last `--test-ratio` to test. Noise is split the same way with `--seed + 1`. A file is never cut into pieces, so no recording appears in two splits. With 3 or more files each split gets at least one. Foreground noise is train-only.

   **Split by speaker (`--split-by speaker`).** Speech is split by whole speaker instead of by file, so the voices in val and test never appear in training. The speaker comes from the file name: `tef_01033_00007107192.wav` belongs to speaker `tef_01033`, and the letters before the number (`tef`, `tem`) are its group. Each group is split on its own, so val and test get both male and female speakers. A file name that does not match counts as its own speaker. Use it whenever you have speaker ids and a modest number of speakers. Noise is always split by file.
3. **Convert and copy.** Decodes each file to 48 kHz mono and writes it to `<out>/<split>/<kind>/<name>.wav`. Duplicate names get `_2`, `_3`. Each file gets a row in `manifest.csv`.
4. **Concatenate to PCM.** Joins all train speech into `pcm/train_speech.pcm`, all train noise into `pcm/train_noise.pcm`, and the same for val. This is the raw 16-bit 48 kHz format `dump_features` reads. Files shorter than 21 s in total are repeated, because `dump_features` reads 20 s windows. Without foreground noise, the noise PCM is copied as `*_fg_noise.pcm`.
5. **Clean/noisy pairs for val and test.** Each speech file of the split is paired with a noise file of the same split (first speech with first noise, second with second, and so on, wrapping around). The pair is mixed at every SNR in `--mix-snrs`. The noise segment is a random crop, scaled so that clean power ÷ noise power equals the SNR. Both files are scaled down together if the mix would clip. Pairs are saved with the same file name under `mixes/clean/` and `mixes/noisy/` and listed in `mixes.csv`.
6. **Training features.** Runs `rnnoise/dump_features` (`--jobs` processes in parallel) on the train PCM to make `features/train.f32` with `--train-sequences` sequences, and on the val PCM to make `features/val.f32` with `--val-sequences`. The size of each file is checked. For every sequence, `dump_features`:
   - picks a random 20 s window of speech and of noise, sometimes with leading silence
   - picks a random speech level and a random noise level (so a random SNR). About 1 in 8 sequences gets no background noise and about 1 in 12 gets very quiet noise. Foreground noise is used in about 1 in 8
   - applies random EQ filters to speech and noise, a random low-pass bandwidth, and reverb if `--rir-list` is given
   - computes, per 10 ms frame, the 65 input features from the noisy mix, the 32 ideal band gains from clean ÷ noisy, and a voice-activity label: 98 float32 values per frame, 2,000 frames per sequence
7. **Summary.** Writes `dataset.json` with counts and seconds per split, PCM info, pair counts, feature sizes, and all arguments.

### 8.3 Outputs

```text
data/dataset/online_v1/
  manifest.csv                 every source file: kind, split, name, speaker, file, source, duration_s
  dataset.json                 summary: counts, seconds, pcm, mixes, features, arguments
  train/speech/  train/noise/  train/fg_noise/        48 kHz copies of the train files
  val/speech/    val/noise/                           48 kHz copies of the val files
  val/mixes/clean/<id>.wav     val/mixes/noisy/<id>.wav     val/mixes.csv     for validation metrics
  test/speech/   test/noise/                          48 kHz copies of the test files
  test/mixes/clean/<id>.wav    test/mixes/noisy/<id>.wav    test/mixes.csv    for your final test
  pcm/train_speech.pcm  pcm/train_noise.pcm  pcm/train_fg_noise.pcm  (and val_*)   dump_features input
  features/train.f32           training data      (sequences × 2000 frames × 98 float32)
  features/val.f32             validation-loss data
```

`mixes.csv` columns: `id, clean, noisy, snr_db, speech_source, noise_source, duration_s`. An id such as `arctic_a0002__synthetic_004__snr5` names the speech file, the noise file, and the SNR.

### 8.4 Arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `--speech-dir DIR` | required | Clean speech folder. Repeat to combine several |
| `--noise-dir DIR` | required | Noise-only folder. Repeatable |
| `--fg-noise-dir DIR` | none | Transient-noise folder, train only. Repeatable |
| `--out DIR` | required | Dataset folder to create |
| `--val-ratio` | 0.15 | Fraction of files for validation |
| `--test-ratio` | 0.15 | Fraction of files for test |
| `--split-by` | `file` | `file`, or `speaker` to split speech by whole speakers (names like `tef_01033_0001.wav`, split per group such as male and female) |
| `--seed` | 1234 | Same seed gives the same split and the same pairs |
| `--train-sequences` | 1000 | Number of 20 s training sequences (0.78 MB each) |
| `--val-sequences` | 100 | Number of 20 s validation sequences for `val_loss` (0 = none) |
| `--mix-snrs` | 0 5 10 15 | SNRs in dB for val/test pairs. 0 is very noisy, 15 is mild |
| `--rir-list FILE` | none | Text file, one room-impulse-response path per line (raw float32), adds reverb |
| `--jobs` | min(8, CPUs) | Parallel `dump_features` processes |
| `--skip-features` | off | Only split, convert, and make pairs (no `.f32`) |
| `--overwrite` | off | Delete and rebuild a non-empty `--out` folder |
| `--rnnoise-dir` | `./rnnoise` | Upstream checkout |

How many sequences to use: the sequences are random 20 s windows of the same audio with different levels, filters, and noise, so more sequences means more augmentation, not more speakers. 1,000 is fine for the small online set. Xiph uses 10,000 or more, and 200,000 to train from scratch.

### 8.5 How the split is made, and how to see it

| Split | Becomes | Used for | Never used for |
| --- | --- | --- | --- |
| train | `features/train.f32` | weight updates | scoring |
| val | `features/val.f32`, `val/mixes/` | `val_loss`, validation metrics, choosing the top-N checkpoints | weight updates |
| test | `test/mixes/` | your final comparison with `infer.py` | training and checkpoint choice |

For the online set with default ratios the split is:

- speech: 22 train, 4 val, 4 test
- noise: 17 train, 4 val, 4 test

With 4 SNRs that gives 16 val pairs and 16 test pairs.

```bash
cut -d, -f1,2 data/dataset/online_v1/manifest.csv | sort | uniq -c        # count per kind and split
grep ',test,' data/dataset/online_v1/manifest.csv                          # which files are test
column -s, -t < data/dataset/online_v1/manifest.csv | less -S              # everything
python3 -m json.tool data/dataset/online_v1/dataset.json | head -60        # summary
```

`train.py` prints the same counts at start-up and stores them in `runs/<name>/config.json`.

### 8.6 Train and val only, or mostly test

`--val-ratio` and `--test-ratio` are fractions from 0 to 1. `0.15` is 15% of the files. They are not percentages and not file counts. `--test-ratio 100` does not mean 100 files: the build treats it as 100 times the files and stops. `--test-ratio 1` also stops, because train must keep at least one speech file and one noise file.

The download in section 6 only writes the two raw folders. The build is what makes the split, and you pass those folders in:

| Download output | Build argument |
| --- | --- |
| `data/raw/online/speech/` | `--speech-dir` |
| `data/raw/online/noise/` | `--noise-dir` |

**Train and val only.** Pass `--test-ratio 0`. The files that would have gone to test stay in train. `features/train.f32`, `features/val.f32`, and `val/mixes/` are still written. `test/mixes/` is not. Empty `test/speech/` and `test/noise/` folders are created. Train with `--dataset` as in section 9. There is no held-out test set, so the number you report is the val pairs, and those pairs are also the ones that pick `best.pth`.

```bash
python3 scripts/build_dataset.py \
  --speech-dir data/raw/online/speech \
  --noise-dir  data/raw/online/noise \
  --out data/dataset/online_300 \
  --train-sequences 1000 --val-sequences 100 \
  --test-ratio 0 \
  --jobs 8
```

With 300 speech files and 100 noise files that is 255 / 45 speech and 85 / 15 noise (train / val).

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

With 300 speech files and 100 noise files that leaves 3 speech files and 1 noise file in train, nothing in val, and 297 speech files with 99 noise files in test (1,188 pairs at 0, 5, 10, and 15 dB). No `train.f32` and no `val.f32`. Score it with the folder in section 12.9. The leftover train files are not in that test set.

**What training reads.** `train.py --dataset <folder>` uses `features/train.f32` for the training step, `features/val.f32` for `val_loss`, and `val/mixes.csv` for PESQ, STOI, SI-SDR, and fwSegSNR. It does not read `data/raw/` and it does not read `test/`.

---

## 9. Training

### 9.1 Command

```bash
python3 scripts/train.py \
  --dataset data/dataset/online_v1 \
  --output runs/online_v1_ft \
  --gpus 0,1 \
  --epochs 10 --batch-size 16 --lr 1e-4 \
  --val-metrics pesq,stoi,si_sdr,fwsegsnr \
  --select-metric pesq --top-n 3
```

This fine-tunes the released model on GPUs 0 and 1, validates every epoch with four metrics, ranks epochs by PESQ, and keeps the 3 best. Add `--last-n 3` to also keep the 3 most recent epochs.

Before anything is trained, `train.py` prints every parameter it will use (section 9.7). Then the training start-up output follows:

```text
model: 2884769 weights
validation metrics ['pesq', 'stoi', 'si_sdr', 'fwsegsnr'] on 16 clean/noisy pairs from .../val/mixes.csv
devices: cuda:0, cuda:1 | train sequences: 1000 | batch 16 per device, 32 per step | 31 steps per epoch
select metric: pesq (higher is better), top-3, last-1
validating the --init model as epoch 0 (baseline)
[epoch 0] val_loss=0.1687  pesq=2.58  stoi=0.989  si_sdr=14.49  fwsegsnr=...  si_sdri=6.94  pesq=2.585  top-3
epoch 1/10: 100%|██████| 31/31 [..., loss=0.0874]
[epoch 1] train_loss=0.0874  val_loss=0.1188  pesq=2.64 ...  top-3
...
done. run folder: .../runs/online_v1_ft
  best checkpoint: .../runs/online_v1_ft/checkpoints/best.pth
  ...
  analysis:        .../runs/online_v1_ft/analysis/train_report.html
```

### 9.2 How training works

1. **Setup.** Reads the dataset paths, checks the options, picks the devices from `--gpus`, prints all parameters (section 9.7), and writes `config.json` and `run_params.txt`.
2. **One process per GPU.** With several GPUs, each GPU gets its own process (PyTorch DistributedDataParallel). Each process builds the upstream `RNNoise` network and loads the `--init` weights. With `--sparsity keep` it records which GRU weights are zero.
3. **Data.** `train.f32` is memory-mapped (not loaded into RAM) and cut into sequences of `--sequence-length` frames. Each item gives the network the 65 features and gives the loss the 32 target gains and the VAD label. With several GPUs each GPU gets a different, freshly shuffled share every epoch.
4. **Epoch 0.** The `--init` model is validated first, unchanged, so you have the baseline in the same logs.
5. **One epoch.** For every batch:
   - the network predicts gains and VAD
   - the loss is computed (section 10.2)
   - gradients are computed and averaged across GPUs
   - AdamW updates the weights
   - the zero pattern is re-applied (`--sparsity keep`)
   - the learning rate is lowered slightly

   GRU states carry over from one batch to the next, as in the upstream trainer.
6. **Validation** runs on the first GPU, every `--val-every` epochs and always on the last:
   - `val_loss` on `features/val.f32`.
   - If `--val-metrics` is set, the current weights are exported to C, a denoiser is compiled (about 10 s), and every val noisy file is denoised and scored against its clean file. The noisy file itself is also scored, as the baseline.
7. **Top-N.** The epoch's `--select-metric` value is compared with the kept epochs. If it is in the top `--top-n`, it is saved as `epoch_XXX.pth`. A checkpoint that drops out of the top-N is deleted. `best.pth` is a copy of rank 1. `top_n.csv` is rewritten, `train_log.csv` and `val_metrics_per_file.csv` get new rows, and `last.pth` (with optimizer state) is overwritten.
8. **Last-N.** With `--last-n N` (N above 1), a copy of `last.pth` is also stored as `checkpoints/last_n/epoch_XXX.pth` and only the N newest epochs are kept, whatever their score. This is independent of top-N, so you can compare the best epochs with the final ones, or resume from an earlier epoch.
9. **At the end.** `analysis/train_report.html` is written (section 9.8).

### 9.3 Choosing GPUs

| `--gpus` | Uses |
| --- | --- |
| `auto` (default) | All visible GPUs, or CPU if there are none |
| `0` | GPU 0 only |
| `1` | GPU 1 only |
| `0,1` | GPUs 0 and 1 |
| `all` | All visible GPUs |
| `cpu` | CPU only |

`--batch-size` is **per GPU**: `--gpus 0,1 --batch-size 16` trains on 32 sequences per step, with half as many steps per epoch as one GPU would take. Check that both GPUs are busy with `watch -n 2 nvidia-smi`. The start-up line `devices: cuda:0, cuda:1` confirms the choice. During validation the second GPU waits.

### 9.4 Validation options and top-N

| Argument | Default | Meaning |
| --- | --- | --- |
| `--val-metrics` | `none` | Your choice: `none` (no audio metrics), `all`, or a list from `pesq,stoi,si_sdr,fwsegsnr,dnsmos` |
| `--dnsmos-onnx` | `models/dnsmos/sig_bak_ovr.onnx` | DNSMOS model. Used only when `dnsmos` is in `--val-metrics` |
| `--val-every N` | 1 | Validate every N epochs (the last epoch always) |
| `--val-max-files N` | 0 | Score only the first N val pairs (0 = all) |
| `--save-val-audio` | off | Keep the denoised val files per epoch in `val_audio/epoch_XXX/` |
| `--no-baseline` | off | Skip the epoch-0 validation of the `--init` model |
| `--select-metric` | `auto` | Which value ranks checkpoints (table below) |
| `--top-n N` | 3 | How many best checkpoints to keep |
| `--last-n N` | 1 | Also keep the N most recent epochs in `checkpoints/last_n/`, whatever their score. `last.pth` is always the newest. 1 = `last.pth` only |
| `--save-every N` | 0 | Also keep every N-th epoch, whatever its rank |
| `--patience N` | 0 | Stop training when the best checkpoint has not changed for N validated epochs (0 = off, train every epoch). Needs a validation metric, not `train_loss`. Section 9.4 explains what it does and does not do |
| `--no-plots` | off | Do not write `analysis/train_report.html` at the end (section 9.8) |
`val_loss` is always computed when `features/val.f32` exists, even with `--val-metrics none`, because it is fast.

| `--select-metric` | Better when | Requires |
| --- | --- | --- |
| `pesq`, `stoi`, `si_sdr`, `fwsegsnr` | higher | that metric in `--val-metrics` |
| `si_sdri` | higher | `si_sdr` in `--val-metrics` |
| `dnsmos_ovrl` | higher | `dnsmos` in `--val-metrics` |
| `val_loss` | lower | `features/val.f32` |
| `train_loss` | lower | nothing. Weakest choice, because it cannot detect overfitting |
| `auto` | | `pesq` if requested, else the first requested metric, else `val_loss`, else `train_loss` |

Epoch 0 takes part in the ranking. If no trained epoch beats the pretrained model, rank 1 is epoch 0 and `best.pth` is the pretrained weights.

**Early stopping (`--patience N`).** When the best checkpoint has not changed for N validated epochs, training stops, and the log says `early stop after epoch E`. Use it with a validation metric (`--select-metric val_loss`, `pesq`, ...). It is off by default. It saves time on long runs, but it does not change the model you get: `best.pth` is the same checkpoint either way. It does not reduce overfitting by itself. To reduce overfitting, use more varied training data, fewer epochs or a smaller `--lr`, and keep the pretrained starting point.

### 9.5 Outputs: where the checkpoints are

```text
runs/online_v1_ft/
  config.json                  all arguments, devices, environment, derived plan   (at start)
  run_params.txt               the parameter block printed before training         (at start)
  train_log.csv                one row per epoch                                   (each epoch)
  val_metrics_per_file.csv     one row per val audio file per validated epoch      (each epoch)
  top_n.csv                    current top-N ranking                               (each epoch)
  checkpoints/
    best.pth                   rank-1 checkpoint: use this for testing and inference
    epoch_XXX.pth              the other kept top-N epochs
    last.pth                   latest epoch + optimizer state, for --resume
    last_n/epoch_XXX.pth       the N most recent epochs, only with --last-n N (N above 1)
  val_audio/epoch_XXX/*.wav    only with --save-val-audio
  analysis/train_report.html   the training report with all plots embedded         (at the end, section 9.8)
```

Everything appears while training runs. Watch it from a second terminal:

```bash
column -s, -t < runs/online_v1_ft/top_n.csv
column -s, -t < runs/online_v1_ft/train_log.csv | less -S
ls -lt runs/online_v1_ft/checkpoints/
```

| File | Columns |
| --- | --- |
| `train_log.csv` | `epoch, lr, train_loss, train_gain_loss, train_vad_loss, val_loss, val_gain_loss, val_vad_loss`, the mean of every val metric, the same metric on the noisy input (`<metric>_noisy`), `si_sdri, select_metric, score, checkpoint_status` (`top-3` if kept), `epoch_seconds, val_seconds` |
| `val_metrics_per_file.csv` | `epoch, id, snr_db`, every metric for the denoised file, `<metric>_noisy`, `si_sdri`, and the `clean, noisy, enhanced` paths |
| `top_n.csv` | `rank, epoch, select_metric, score, checkpoint`, then every logged value of that epoch |

Each checkpoint is a normal upstream-format `.pth` (`model_args`, `model_kwargs`, `state_dict`, `epoch`), so Xiph's `dump_rnnoise_weights.py` can read it too.

### 9.6 All training arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| **Data** | | |
| `--dataset DIR` | | A built dataset. Sets the next three paths |
| `--train-features FILE` | `<dataset>/features/train.f32` | Training features |
| `--val-features FILE` | `<dataset>/features/val.f32` | Features for `val_loss` |
| `--val-mixes FILE` | `<dataset>/val/mixes.csv` | Clean/noisy pairs for validation metrics |
| `--sequence-length` | 2000 | Frames per training item |
| **Model** | | |
| `--init` | `pretrained` | `pretrained` (= `rnnoise/models/rnnoise10Gb_15.pth`), any `.pth`, or `none` for random weights |
| `--cond-size` | from `--init` (128) | Convolution width |
| `--gru-size` | from `--init` (384) | GRU width |
| `--sparsity` | `keep` | `keep`, `schedule`, or `none` |
| **Optimisation** | | |
| `--epochs` | 10 | Number of the last epoch |
| `--batch-size` | 16 | Sequences per GPU per step |
| `--lr` | 1e-4 | Starting learning rate |
| `--lr-decay` | 5e-5 | Learning-rate decay per step |
| `--gamma` | 0.25 | Perceptual exponent in the loss |
| `--seed` | 42 | Random seed |
| **Hardware** | | |
| `--gpus` | `auto` | Section 9.3 |
| `--num-workers` | 4 | Data-loading worker processes per GPU |
| **Validation and checkpoints** | | Section 9.4 |
| `--output DIR` | required | Run folder. Must be new unless `--resume` is given |
| `--resume FILE` | | `<run>/checkpoints/last.pth` (section 14) |
| `--patience N` | 0 | Early stop after N validated epochs without a new best (section 9.4) |
| `--rnnoise-dir` | `./rnnoise` | Upstream checkout |

Every hyperparameter is explained in section 10.

### 9.7 Parameters printed before training

Right after the arguments are checked, and before any GPU work starts, `train.py` prints one block with everything this run will use. Read it before you leave a long run unattended; press Ctrl-C if something is wrong. The same block is saved to `runs/<name>/run_params.txt` (appended on `--resume`, so the history of a run stays in one file), and the values are saved in `config.json`.

```text
============================== training run ==============================
[run]            start time, host, the exact command line, output folder, resume file
[software]       Python, PyTorch and CUDA versions, git commit of this project and of rnnoise/
[data]           dataset, feature files with sequence counts and hours per pass, val pairs, file split
[model]          --init (resolved path), cond/gru size, sparsity
[optimisation]   epochs, batch size, learning rate (and its value at the last step), decay, gamma, seed
[plan]           GPUs with names and memory, sequences per step, steps per epoch, total steps, whether epoch 0 is validated
[hardware]       --gpus, data workers
[validation]     metrics, how often, how many pairs
[checkpoints]    select metric, top-n, last-n, save-every, whether analysis plots are on
[other]          any argument not listed above, so nothing is hidden
[warnings]       only if something is wrong, for example too few sequences to fill one batch
==========================================================================
```

### 9.8 Analysis report (RCA)

When training ends, `train.py` writes one file, `runs/<name>/analysis/train_report.html` (skip it with `--no-plots`). Open it in any browser. It has no separate image files: every plot is embedded in the page, so you can copy or send the single file. You can also build it yourself at any time, even while training is still going, because it only reads the run folder:

```bash
python3 scripts/plot_run.py runs/online_v1_ft
```

The report has these parts:

| Part | What it shows | Use it to find |
| --- | --- | --- |
| Run settings | The arguments, devices, number of sequences and steps, the project commit and the command | What exactly was run |
| Result | Epoch 0 (the `--init` model), the best checkpoint and the last epoch side by side with the noisy-input scores | Whether training beat the starting point |
| Checkpoints kept | The top-N ranking and the last-N files | Which checkpoint to use |
| Findings | Rule-based hints, tagged ok, check or info | A first diagnosis to check against the plots |
| Plot: loss | Train and validation loss per epoch, the epoch-0 loss, the best checkpoint, the gap between the curves; gain and VAD loss separately | Overfitting (validation loss rises while train loss falls), under-training (both still falling), a model worse than the starting point |
| Plot: validation metrics | Every validation metric per epoch against the noisy input and the epoch-0 model | Whether quality still improves, and whether the best epoch is also best for the other metrics |
| Plot: learning rate and time | Learning rate and seconds per epoch (training and validation) | A learning rate that decays too fast or too slow, slow validation |
| Plot: metrics by SNR | Metrics grouped by the input SNR of the validation pairs: noisy input, epoch 0, best, last | Conditions where the model is weak, for example 0 dB |
| Plot: per-file change | Change per validation file, best epoch against epoch 0, worst files at the top | Single files or speakers that get worse |

The findings are rule-based hints, not conclusions: whether the best epoch beat the `--init` model, a plateau (no gain over the last 20% of epochs), overfitting (validation loss lowest earlier than the last epoch while train loss still falls), a generalisation gap (validation loss above 1.3 times train loss), diverged or spiking loss, files and SNRs where the model got worse, and a small training set. The report needs `matplotlib` (listed in `requirements.txt`); if it is missing, training still finishes and prints how to install it.

---

## 10. Hyperparameters

### 10.1 Command-line hyperparameters

Change these on the command line. The defaults are defined in `scripts/train.py`, in `parse_args()` (the `opt` and `model` argument groups, roughly lines 45-58). Edit the `default=` values there to change a default permanently.

| Hyperparameter | Default | Upstream default | What it does | When to change it |
| --- | --- | --- | --- | --- |
| `--lr` | 1e-4 | 1e-3 | Size of each weight update | 1e-4 for fine-tuning: small steps keep what the pretrained model knows. 1e-3 only with `--init none` |
| `--lr-decay` | 5e-5 | 5e-5 | Learning rate at step *s* is `lr / (1 + lr_decay × s)`. After 20,000 steps it is half of `--lr` | Rarely. Larger values decay faster |
| `--epochs` | 10 | 200 | Passes over `train.f32` | Raise until `val_loss` and the select metric stop improving. Top-N keeps the best epochs anyway |
| `--batch-size` | 16 per GPU | 128 | Sequences per step on each GPU | Lower if GPU memory runs out. Must not exceed `train sequences ÷ number of GPUs` |
| `--sequence-length` | 2000 (20 s) | 2000 | Frames per item. The GRU learns time context over this length | Lower (for example 1000) only to save memory |
| `--gamma` | 0.25 | 0.25 | Gains are raised to this power before the error is taken. Values below 1 weight errors on small gains (strong suppression) more, closer to how loudness is heard | Keep at 0.25 |
| `--init` | `pretrained` | random | Starting weights | `pretrained` for small data. A previous `best.pth` to keep improving. `none` only with hours of audio |
| `--cond-size`, `--gru-size` | 128, 384 | 128, 384 | Width of the network | Only with `--init none`. With an init checkpoint they must match it |
| `--sparsity` | `keep` | dense unless `--sparse` | `keep`: re-apply the released model's zero pattern (about 66% of GRU weights) after every step, so the model stays as fast as the original. `schedule`: upstream gradual pruning. `none`: dense | `keep` for fine-tuning. `schedule` when training from scratch |
| `--seed` | 42 | none | Shuffling and initialization | To repeat a run exactly, or to vary it |
| `--num-workers` | 4 | 4 | Data-loading processes per GPU | Lower if the machine has few CPU cores |

Data-side settings in `build_dataset.py` matter as much: `--train-sequences` (how much augmented data), `--mix-snrs` (how hard validation and test are), and `--rir-list` (reverb). Their defaults are in `scripts/build_dataset.py`, in `main()`, the `parser.add_argument` lines (roughly lines 186-200).

### 10.2 Fixed hyperparameters, and where they are in the code

These match the upstream trainer and have no command-line flag. Change them in the code only if you know why.

| What | Value | File and place |
| --- | --- | --- |
| Loss | `gain_loss + 0.001 × vad_loss` | `scripts/train.py`, function `compute_loss()` |
| Gain loss | `mean((1 + 5 × vad) × mask × (pred_gain^γ − target_gain^γ)²)`: errors on speech frames count 6× | `scripts/train.py`, `compute_loss()` (the `5.0` factor) |
| VAD loss | Weighted binary cross-entropy on the voice-activity output | `scripts/train.py`, `compute_loss()` |
| Optimizer | AdamW, betas (0.8, 0.98), eps 1e-8 | `scripts/train.py`, `worker()`, line with `torch.optim.AdamW` |
| LR schedule | `LambdaLR(1 / (1 + lr_decay × step))` | `scripts/train.py`, `worker()`, line with `LambdaLR` |
| Sparse-weight threshold | A GRU weight matrix with more than 5% zeros gets its mask kept | `scripts/train.py`, `worker()`, the `masks` block |
| `--sparsity schedule` timing | Pruning from step 6,000 to 20,000, every 100 steps | upstream `rnnoise/torch/rnnoise/rnnoise.py`, top of file |
| Network layout | conv 65→128→384, 3 × GRU 384, dense outputs | upstream `rnnoise/torch/rnnoise/rnnoise.py`, class `RNNoise` |
| Features per frame | 65 inputs + 32 gains + 1 VAD = 98 floats | upstream `dump_features` (`src/denoise.c`). `FEATURE_DIM = 98` in `scripts/train.py` |

### 10.3 Recommended settings

| Situation | Settings |
| --- | --- |
| Small dataset (the online set, about 10 local files) | `--init pretrained --lr 1e-4 --epochs 10-20 --batch-size 16 --val-metrics pesq,stoi,si_sdr,fwsegsnr --select-metric pesq --top-n 3` |
| Continue from your last good model on new data | the same, with `--init runs/<old run>/checkpoints/best.pth` |
| Hours of audio, from scratch | `--init none --lr 1e-3 --sparsity schedule --batch-size 128`, about 75,000 total steps, `--train-sequences 10000` or more |
| Quick pipeline check | `--epochs 1 --val-metrics pesq --val-max-files 4` |

Signs to watch in `train_log.csv`:

- `val_loss` rises while `train_loss` falls: the model is memorizing the training sentences. Rely on top-N and add data.
- The select metric never beats epoch 0: the pretrained model is better for this data. Keep it.

---

## 11. Testing a trained checkpoint

### 11.1 Read the ranking

```bash
column -s, -t < runs/online_v1_ft/top_n.csv
```

Rank 1 is `best.pth`. If epoch 0 is rank 1, training never beat the pretrained model on the validation pairs.

### 11.2 Score on the held-out test pairs

The validation pairs helped pick the checkpoint, so their scores are slightly optimistic. The test pairs were never used. Run both models on them:

```bash
python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth \
  --input data/dataset/online_v1/test/mixes/noisy \
  --clean-dir data/dataset/online_v1/test/mixes/clean \
  --output outputs/test_best --metrics pesq,stoi,si_sdr,fwsegsnr

python3 scripts/infer.py --model pretrained \
  --input data/dataset/online_v1/test/mixes/noisy \
  --clean-dir data/dataset/online_v1/test/mixes/clean \
  --output outputs/test_pretrained --metrics pesq,stoi,si_sdr,fwsegsnr
```

Each run prints the mean of every metric, for the denoised output and for the noisy input, and writes per-file rows to `inference.csv`. Side-by-side summary:

```bash
python3 - <<'EOF'
import csv, statistics as s
cols = ["pesq", "stoi", "si_sdr", "fwsegsnr", "si_sdri"]
for name in ["test_pretrained", "test_best"]:
    rows = list(csv.DictReader(open(f"outputs/{name}/inference.csv")))
    print(f"{name:16s}", "  ".join(f"{c}={s.mean(float(r[c]) for r in rows if r[c]):.3f}" for c in cols))
EOF
```

The trained model is better when PESQ, STOI, fwSegSNR, and SI-SDRi are all higher than for the pretrained model.

### 11.3 Another epoch

Replace `best.pth` with any kept checkpoint, for example `runs/online_v1_ft/checkpoints/epoch_007.pth`.

### 11.4 Your own recordings

```bash
python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth --input audio_sample --output outputs/audio_sample_best
python3 scripts/infer.py --model pretrained                            --input audio_sample --output outputs/audio_sample_pretrained
```

These recordings have no clean version, so PESQ, STOI, SI-SDR, and fwSegSNR cannot be computed. `--metrics dnsmos` can still score them (section 3.5). Listen to the output. A model fine-tuned on Arctic speech and synthetic noise may not improve real-world noise. Training with your own noise (section 7) is what changes that.

---

## 12. Inference

`scripts/infer.py` denoises **one audio file or a whole folder**, with **the pretrained model or any trained checkpoint**.

```bash
python3 scripts/infer.py --model MODEL --input INPUT --output OUTPUT [options]
```

### 12.1 Choosing the model

| `--model` value | Model used |
| --- | --- |
| `pretrained` | The official released RNNoise weights (from `rnnoise/rnnoise_data-<hash>.tar.gz`). The same model as the stock `rnnoise_demo` |
| `runs/<run>/checkpoints/best.pth` | Your best trained checkpoint |
| `runs/<run>/checkpoints/epoch_XXX.pth` or `last.pth` | Any other checkpoint from a run |
| `rnnoise/models/rnnoise10Gb_15.pth` | The released PyTorch checkpoint (the starting point of `--init pretrained`) |
| a folder containing `rnnoise_data.c` and `rnnoise_data.h` | Weights you exported yourself |

A `.pth` is exported and compiled once (about 10 s, printed), then cached in `.cache/` by its file hash.

### 12.2 Arguments

| Argument | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--model` | yes | | Section 12.1 |
| `--input` | yes | | One audio file, or a folder of audio files. Formats: `.wav .flac .mp3 .ogg .m4a .aac .opus .webm .wma`. Any sample rate, mono or stereo |
| `--output` | yes | | Output folder. When `--input` is one file, it can also be a `.wav` path |
| `--recursive` | no | off | Also process sub-folders. The folder tree is recreated under `--output` |
| `--keep-input-rate` | no | off | Save each output at its input's sample rate instead of 48 kHz |
| `--clean-dir` | no | | Folder of clean references with the same file names. Needed for PESQ, STOI, SI-SDR, and fwSegSNR |
| `--metrics` | no | `none` | `none`, `all`, or a list from `pesq,stoi,si_sdr,fwsegsnr,dnsmos` |
| `--dnsmos-onnx` | no | `models/dnsmos/sig_bak_ovr.onnx` | DNSMOS model. Used only for `dnsmos` |
| `--csv` | no | `<output>/inference.csv` | Where to write the results CSV |
| `--rnnoise-dir` | no | `./rnnoise` | Upstream checkout |
| `--cache-dir` | no | `./.cache` | Compiled-model cache |
| `--plots` | no | off | Write `<output>/analysis/inference_report.html` with waveform, spectrogram, per-file and per-SNR plots (section 12.8). Needs matplotlib |
| `--plot-best` | no | 2 | Waveform and spectrogram plots for the N files that improved most (section 12.8) |
| `--plot-worst` | no | 2 | Waveform and spectrogram plots for the N files that improved least or got worse |
| `--plot-seconds` | no | 10 | Seconds of each file shown in the waveform and spectrogram plots |

### 12.3 Single file or folder

| `--input` | `--output` | Files written |
| --- | --- | --- |
| `audio_sample/a.wav` | `outputs/a_denoised.wav` | `outputs/a_denoised.wav` |
| `audio_sample/a.mp3` | `outputs/x` | `outputs/x/a.wav` |
| `audio_sample` | `outputs/x` | `outputs/x/<name>.wav` for every file directly in `audio_sample` |
| `audio_sample` + `--recursive` | `outputs/x` | the same, including sub-folders, with the same tree |

`inference.csv` is written next to the outputs in every case.

### 12.4 Examples

```bash
# pretrained model, one file
python3 scripts/infer.py --model pretrained --input audio_sample/clip1.wav --output outputs/clip1_pretrained.wav

# trained model, one file
python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth --input audio_sample/clip1.wav --output outputs/clip1_best.wav

# pretrained model, whole folder
python3 scripts/infer.py --model pretrained --input audio_sample --output outputs/audio_sample_pretrained

# trained model, whole folder with sub-folders, outputs at the original sample rates
python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth --input audio_sample \
  --output outputs/audio_sample_best --recursive --keep-input-rate

# folder with clean references and scores
python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth \
  --input data/dataset/online_v1/test/mixes/noisy --clean-dir data/dataset/online_v1/test/mixes/clean \
  --output outputs/test_best --metrics pesq,stoi,si_sdr,fwsegsnr
```

### 12.5 How it processes a file

1. Decodes the file with ffmpeg to 48 kHz mono.
2. Feeds it through the compiled denoiser for the chosen model.
3. Removes the denoiser's 10 ms start-up delay, so the output is the same length as the input and lines up with it sample for sample.
4. Saves the output as 16-bit wav.
5. If `--metrics` is given, scores the output and the input (against the clean file when `--clean-dir` has one with the same name).

### 12.6 The CSV

| Column | Meaning |
| --- | --- |
| `input`, `output`, `clean` | File paths (`clean` is empty when there is no match) |
| `model` | The `--model` value |
| `input_rate` | Sample rate of the input file |
| `duration_s`, `process_s`, `realtime_factor` | Audio length, processing time, and how many times faster than real time |
| `pesq`, `stoi`, `si_sdr`, `fwsegsnr`, `dnsmos_ovrl` | Scores of the denoised file (only the requested ones) |
| `<metric>_input` | The same score for the input before denoising |
| `si_sdri` | `si_sdr − si_sdr_input` |

### 12.7 Scoring one file by hand

```bash
python3 scripts/evaluate.py --clean clean.wav --noisy noisy.wav --enhanced denoised.wav \
  --metrics pesq,stoi,si_sdr,fwsegsnr --json-out score.json
```

| Argument | Meaning |
| --- | --- |
| `--enhanced` | Denoised file (required) |
| `--clean` | Clean reference |
| `--noisy` | Noisy input, for the baseline column and SI-SDRi |
| `--metrics` | As for `infer.py`. Default `pesq,stoi,si_sdr,fwsegsnr` |
| `--compensate-ms` | Drop this many milliseconds from the start of clean and noisy. Keep 0 for `infer.py` outputs |
| `--json-out` | Also save the scores as JSON |
| `--self-test` | Check that the metric code works on a synthetic signal |

### 12.8 Inference report

Add `--plots` to `infer.py` to write one file, `<output>/analysis/inference_report.html`, next to the outputs. Open it in any browser. Every plot is embedded in the page, so there are no separate image files.

```bash
python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth \
  --input data/dataset/online_v1/test/mixes/noisy --clean-dir data/dataset/online_v1/test/mixes/clean \
  --output outputs/test_best --metrics pesq,stoi,si_sdr,fwsegsnr --plots
```

| Part | Needs | What it shows |
| --- | --- | --- |
| Run and summary | `--metrics` (and `--clean-dir` for the reference metrics) | The model, input, number of files, speed, and a table of the mean of each metric for the noisy input and the denoised output |
| Waveform and spectrogram, one block per chosen file | `--clean-dir` and `--metrics` to choose the files; the plots themselves need nothing | For the `--plot-worst` worst and the `--plot-best` best files (worst first), the first `--plot-seconds` seconds: noisy input, denoised output, and the removed part (noisy minus denoised) as waveforms, then the spectrograms of the noisy input and the denoised output. Each block is labelled with its rank and score change, for example `worst #1 (PESQ -0.103)` |
| Per-file metrics | `--clean-dir` and `--metrics` | Each metric for every file, noisy input against denoised. Shows where the model helps and where it makes a file worse |
| Metrics by input SNR | `--clean-dir`, and file names that contain `snr<dB>` | Mean of each metric per input SNR, noisy against denoised, with the spread across files. Test-pair names from section 8 contain the SNR |

A part that cannot be built is replaced by a short note that says what is missing. The report also lists how to read the plots:
- **Waveform:** the denoised output should follow the speech, and the removed part should look like noise. If the removed part has the shape of speech, the model is cutting speech.
- **Spectrogram:** noise shows as energy in gaps between words. It should be lower in the denoised output, and the speech bands should stay.
- **Per-file and per-SNR:** the denoised bars should be higher than the noisy ones. Files where the denoised bar is lower are the cases to listen to.

**Which files get waveform and spectrogram plots.** Files are ranked by the change of one score, denoised minus noisy input: PESQ, or the first of SI-SDR, STOI, fwSegSNR, DNSMOS OVRL that is available. The defaults show the 2 worst and the 2 best files (`--plot-worst 2 --plot-best 2`). Set a flag to 0 to skip that group, or raise it for more. With fewer files than requested, each file is shown once. Without scores (no `--clean-dir` and `--metrics`) there is nothing to rank by, so the first files are plotted instead and the report says so. The per-file and per-SNR plots always cover every file.

The waveform and spectrogram plots show only the first `--plot-seconds` of each file, to keep the page small. The scores use the full file.

To compare the pretrained and trained models side by side, run `plot_inference.py` on two output folders that were both made with `--metrics`:

```bash
python3 scripts/plot_inference.py --compare outputs/test_pretrained outputs/test_best \
  --labels pretrained trained --out outputs/compare
```

This writes `outputs/compare/compare_report.html`, with a table and a chart of the mean of each metric for the noisy input and both runs. Run both models on the same test pairs, or the numbers are not comparable.

Plots need matplotlib, which is listed in `requirements.txt`. If it is missing, `infer.py --plots` stops before processing any file and prints the install command.

### 12.9 Data folder inference needs

`infer.py` does not read `features/`, `pcm/`, `manifest.csv`, or `mixes.csv`. It reads audio files. A dataset from section 8 already has the test set in the shape it expects:

```text
data/dataset/<name>/test/mixes/
  noisy/   the files to denoise. This is --input
  clean/   the matching reference, same file name. This is --clean-dir
```

```bash
DS=data/dataset/online_v1
python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth \
  --input $DS/test/mixes/noisy --clean-dir $DS/test/mixes/clean \
  --output outputs/test_best --metrics pesq,stoi,si_sdr,fwsegsnr --plots
```

| Rule | What it means |
| --- | --- |
| `--input` is the noisy folder | every audio file directly in that folder is denoised. Sub-folders are skipped unless you pass `--recursive` |
| `--clean-dir` is the clean folder | a score is computed only when a clean file has the same name. `arctic_a0001.wav` in `noisy/` matches `arctic_a0001.wav` in `clean/` |
| Same names, not the CSV | `test/mixes.csv` is not read. The file name is the link between the two sides |
| One file is enough | `--input noisy.wav --output denoised.wav` denoises that file. Scores still need `--clean-dir` and `--metrics` |
| Accepted types | `.wav .flac .mp3 .ogg .m4a .aac .opus .webm .wma`, any sample rate, mono or stereo. The output is 48 kHz mono wav unless you pass `--keep-input-rate` |
| No clean file | the file is still denoised and written. PESQ, STOI, SI-SDR, and fwSegSNR are skipped. `dnsmos` still runs, and it writes `dnsmos_ovrl` |

Do not pass `--input test/mixes`. That folder holds `clean/` and `noisy/` as sub-folders, so without `--recursive` nothing is found, and with `--recursive` the clean files would be denoised too. Point `--input` at `test/mixes/noisy` and `--clean-dir` at `test/mixes/clean`.

The same shape works for a hand-made set: one folder of noisy files, one folder of clean files, matching names. It does not have to come from `build_dataset.py`. A build made with `--test-ratio 0` (section 8.6) has no `test/mixes/`; score `val/mixes/noisy` against `val/mixes/clean` instead, and remember those pairs also picked the checkpoint.

---

## 13. Metrics

### 13.1 Short version

Denoising has no "accuracy", because nothing is classified. Instead each metric measures either how close the output is to the clean speech (needs the clean file) or how good it sounds on its own.

| Metric | Column | Needs clean? | Range | Better | In one line |
| --- | --- | --- | --- | --- | --- |
| PESQ | `pesq` | yes | 1.0 to 4.5 | **higher** | Predicted listener quality rating |
| STOI | `stoi` | yes | 0 to 1 | **higher** | How intelligible the words are |
| SI-SDR | `si_sdr` | yes | about −20 to 30 dB | **higher** | How much of the output is the clean speech vs. noise and distortion |
| SI-SDRi | `si_sdri` | yes | dB, can be negative | **higher** | SI-SDR gained by denoising |
| fwSegSNR | `fwsegsnr` | yes | −10 to 35 dB | **higher** | Per-band, per-frame SNR weighted toward speech bands |
| DNSMOS OVRL | `dnsmos_ovrl` | no | 1 to 5 | **higher** | Predicted overall quality. Needs the model in section 3.5 |
| Training loss | `train_loss` | | ≥ 0 | **lower** | Training error on training data |
| Validation loss | `val_loss` | | ≥ 0 | **lower** | Same error on validation data |

Columns ending in `_noisy` (training logs) or `_input` (inference CSV) are the same metric for the unprocessed noisy audio. A useful model scores above them.

### 13.2 In detail

All audio metrics resample both signals to 16 kHz first and trim them to the same length.

**PESQ (Perceptual Evaluation of Speech Quality, wideband, ITU-T P.862.2).** It aligns the clean and denoised signals and maps both to a model of human hearing (loudness per critical band). It then measures audible differences and converts them to a mean-opinion-score scale of 1.0 (bad) to 4.5 (no audible difference). It punishes muffled speech, "musical" noise artifacts, and lost consonants. It is the most widely reported speech-enhancement score. Implementation: the `pesq` package.

**STOI (Short-Time Objective Intelligibility).** It splits both signals into 15 one-third-octave bands. In windows of about 384 ms it correlates the envelope of each band between clean and denoised, then averages. The result, 0 to 1, tracks how many words a listener would understand. A denoiser that removes noise but smears the speech scores lower. Implementation: the `pystoi` package.

**SI-SDR (Scale-Invariant Signal-to-Distortion Ratio).** It finds the scaled copy of the clean signal that best matches the output (the "target"). Everything left over is the "error" (noise + distortion). The score is `10 × log10(target energy ÷ error energy)` in dB. Volume differences do not matter. It is strict: a small timing or phase change lowers it. Implementation: `rnnoise_metrics.si_sdr()`.

**SI-SDRi (SI-SDR improvement).** `SI-SDR(denoised, clean) − SI-SDR(noisy, clean)`. It shows how much denoising helped, independent of how noisy the input was. Positive = better than the input.

**fwSegSNR (frequency-weighted segmental SNR).** In 30 ms frames, both signals are split into 25 critical bands, and the SNR of each band is computed (clean vs. clean-minus-output difference). Bands are weighted by the clean energy (raised to 0.2), so speech bands count most. Each frame's score is clipped to −10..35 dB, then all frames are averaged. It suits RNNoise, which also works per band. Implementation: `rnnoise_metrics.fw_seg_snr()` (Loizou's formulation, as in pysepm).

**DNSMOS P.835 OVRL.** A neural network from Microsoft that predicts an overall listener score for the audio alone, with no clean reference. The model file also emits speech and background scores. This setup keeps only `dnsmos_ovrl`. It reads 9 s windows and averages them. Implementation: `rnnoise_metrics.Dnsmos` with `onnxruntime` and `models/dnsmos/sig_bak_ovr.onnx` (section 3.5).

**train_loss and val_loss.** The upstream RNNoise loss (section 10.2): the error between predicted and ideal band gains, weighted toward speech frames, plus a small voice-activity term. It is computed on feature sequences, not on audio. `val_loss` uses `features/val.f32`, which is never trained on.

### 13.3 Reading them together

- PESQ, STOI, fwSegSNR up and SI-SDRi positive: the model is better.
- PESQ up but STOI down: noise is removed at the cost of the speech. Listen before using it.
- `val_loss` up while `train_loss` goes down: overfitting.
- If the trained model does not beat the pretrained model on the test pairs, keep the pretrained one.

The metrics to report: **PESQ, STOI, SI-SDR (with SI-SDRi), fwSegSNR, DNSMOS OVRL**. On a recording with no clean file, only DNSMOS OVRL can be computed.

### 13.4 Where the metrics are used

| Where | How to turn on | Scored files | Output |
| --- | --- | --- | --- |
| Training, every validated epoch | `train.py --val-metrics ...` | `<dataset>/val/mixes/noisy` vs. `clean` | `train_log.csv` (means), `val_metrics_per_file.csv` (per file), `top_n.csv` |
| Choosing checkpoints | `train.py --select-metric ...` | same | which `epoch_XXX.pth` are kept, `best.pth` |
| Testing and inference | `infer.py --metrics ... [--clean-dir ...]` | any file or folder | `inference.csv`, printed means |
| One file | `evaluate.py --metrics ...` | one triple | printed, optional JSON |

### 13.5 Where the metrics are coded

| What | File |
| --- | --- |
| Metric names, ranges, which need a clean file | `scripts/rnnoise_metrics.py`, the `METRICS` and `METRIC_COLUMNS` tables at the top |
| Scoring rate (16 kHz) | `scripts/rnnoise_metrics.py`, `METRIC_RATE` |
| Each metric | `scripts/rnnoise_metrics.py`: `pesq_wb()`, `stoi()`, `si_sdr()`, `fw_seg_snr()`, class `Dnsmos` |
| Running a chosen set | `scripts/rnnoise_metrics.py`, `score()` |
| Which metrics can rank checkpoints, and lower-is-better ones | `scripts/train.py`, `SELECTABLE` and `LOSS_METRICS` at the top |
| Validation scoring loop | `scripts/train.py`, class `Validator` |

To add a metric: implement it in `rnnoise_metrics.py`, add it to `METRICS`, `METRIC_COLUMNS`, and `score()`. Add it to `SELECTABLE` in `train.py` if it should rank checkpoints.

---

## 14. Resume and continue training

Continue an interrupted or finished run in the same folder. `--epochs` is the number of the last epoch, so raise it to train further:

```bash
python3 scripts/train.py --dataset data/dataset/online_v1 --output runs/online_v1_ft --gpus 0,1 \
  --epochs 20 --batch-size 16 --val-metrics pesq,stoi,si_sdr,fwsegsnr --select-metric pesq --top-n 3 \
  --resume runs/online_v1_ft/checkpoints/last.pth
```

Weights, optimizer, learning-rate schedule, and the top-N ranking continue, and the CSVs are appended. With `--last-n N` you can also roll back: pass `--resume runs/online_v1_ft/checkpoints/last_n/epoch_015.pth` to continue from epoch 15. The `last_n/` files of the epochs that are trained again (16 and later) are deleted first, so the folder always matches the timeline of the run. Top-N files of the abandoned epochs stay in `checkpoints/` but are no longer in the ranking, so delete them if you do not need them. The parameter block of every resume is appended to `run_params.txt`. To train on different data, start a new `--output` with `--init runs/online_v1_ft/checkpoints/best.pth` instead.

---

## 15. Upstream trainer only

To train exactly as Xiph documents, on one GPU, without validation or ranking:

```bash
cd rnnoise/torch/rnnoise
python3 train_rnnoise.py ../../../data/dataset/online_v1/features/train.f32 ../../../runs/upstream_ft \
  --initial-checkpoint ../../models/rnnoise10Gb_15.pth --lr 1e-4 --epochs 10 --batch-size 32
cd ../../..
```

It writes `runs/upstream_ft/checkpoints/rnnoise_<epoch>.pth` every epoch. Those checkpoints work with `infer.py --model runs/upstream_ft/checkpoints/rnnoise_10.pth`.

---

## 16. Troubleshooting

| Problem | Cause and fix |
| --- | --- |
| `can't open file '.../rnnoise/torch/rnnoise/scripts/train.py'` | Run from the project folder, not inside `rnnoise/` |
| `speech folder does not exist: .../data/raw/online/speech` | Run `python3 scripts/download_small_dataset.py --root .` (it reuses cached downloads) |
| `training features not found: .../features/train.f32` | The dataset build did not finish. Rerun `build_dataset.py` and wait for `dataset ready` |
| `... already exists. Pick a new --out name or pass --overwrite` | That dataset folder has files. Use a new `--out` or add `--overwrite` |
| `... already has a train_log.csv` | Use a new `--output`, or `--resume <run>/checkpoints/last.pth` |
| `does not look like an RNNoise checkout` | `rnnoise/` is missing or not built. Follow section 3.3, or pass `--rnnoise-dir` |
| `dump_features not found` / `Could not find the released weights` | In `rnnoise/`: `./autogen.sh && ./configure && make` |
| `fatal: detected dubious ownership in repository` | `git config --global --add safe.directory <absolute project path>` |
| Only one GPU busy | Pass `--gpus 0,1`. Check the `devices:` line and `torch.cuda.device_count()`. Unset `CUDA_VISIBLE_DEVICES` if it hides a GPU |
| `... cannot fill one batch` | Fewer sequences than `--batch-size × GPUs`. Lower `--batch-size` or raise `--train-sequences` |
| CUDA out of memory | Lower `--batch-size` (per GPU) or `--sequence-length` |
| `--val-metrics includes dnsmos but ... is missing` or `DNSMOS model not found` | Section 3.5, or leave `dnsmos` out of `--metrics` |
| `pesq` fails to install, or fails with NumPy 2 | `sudo apt-get install python3-dev`, and use the pinned `numpy==1.24.3` |
| `ffmpeg is not on PATH` | Install ffmpeg (section 3.1) |
| `analysis plots skipped (No module named 'matplotlib')` | `python3 -m pip install matplotlib==3.9.4`, then `python3 scripts/plot_run.py runs/<name>` |
| `--plots needs matplotlib` | `python3 -m pip install matplotlib==3.9.4`, then rerun `infer.py` with `--plots` |
| Scores worse than the noisy input | Check that clean and noisy names match, and that the files come from `test/mixes`, which never enter training |
