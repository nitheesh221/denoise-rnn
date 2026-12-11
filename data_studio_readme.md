# Data-Studio: data preparation

This is the data dashboard. It turns raw speech and noise into a dataset folder. ML-Studio does not build datasets. It only trains on a folder this dashboard has already written, passed as `--dataset <folder>`.

Two scripts do the work, and they do not call each other. The download script writes two folders of wav files. The build script reads whatever folders you point it at.

---

## 1. Data preparation

### 1.1 Download the small public set

`scripts/download_small_dataset.py` downloads two public files, caches them, and cuts them into wavs. It does not split train, val, and test, and it does not write features.

```bash
python3 scripts/download_small_dataset.py --root . \
  --speech-count 300 --noise-count 100 --noise-seconds 15
```

| Argument | Default | What it does |
| --- | --- | --- |
| `--root` | required | the `rnnoise_train` folder. Everything is written under `<root>/data` |
| `--speech-count` | 30 | how many CMU Arctic utterances to keep. One English speaker, 16 kHz. The archive holds a little over 1,000. The script stops and prints the count if you ask for more |
| `--noise-count` | 25 | how many noise clips to cut from Xiph `synthetic_noise.sw` (48 kHz mono) |
| `--noise-seconds` | 15 | length of each noise clip. Longer clips means fewer of them fit in the file. The script stops and prints how many fit |

The downloaded archives stay in `data/downloads/` and are reused on the next run. A rerun replaces the wavs in the two output folders. It does not touch `data/dataset/`.

What the command above writes:

```text
data/downloads/
  cmu_us_slt_arctic-0.95-release.tar.bz2    cached speech archive
  synthetic_noise.sw                        cached noise file
  arctic/                                   extracted archive
data/raw/online/speech/
  arctic_a0001.wav ...                      300 files
data/raw/online/noise/
  synthetic_000.wav ...                     100 files, 15 s each, 1,500 s in total
```

The last lines of the script print the speech seconds and these two folder paths. Speech length is not fixed, because each utterance has its own length.

Your own recordings do not go through this script. Put clean speech in one folder and noise in another, and pass those folders to the build. The Telugu set and the DEMAND noise set are used that way.

### 1.2 How the download is passed to the build

The build does not look up the download. You pass the two folders it just wrote:

```bash
python3 scripts/build_dataset.py \
  --speech-dir data/raw/online/speech \
  --noise-dir  data/raw/online/noise \
  --out data/dataset/online_300 \
  --train-sequences 1000 --val-sequences 100 \
  --jobs 8
```

| Download output | Build argument |
| --- | --- |
| `data/raw/online/speech/` | `--speech-dir` |
| `data/raw/online/noise/` | `--noise-dir` |
| a new name you choose | `--out`, for example `data/dataset/online_300` |

`--out` must be a new folder. If that folder already has files, the build stops unless you pass `--overwrite`.

### 1.3 What the build does

`scripts/build_dataset.py` runs these steps in order.

1. Read every audio file in `--speech-dir` and `--noise-dir`. Any sample rate and any channel count is converted to mono 48 kHz.
2. Split the files. The default is 70% train, 15% val, 15% test (`--val-ratio 0.15`, `--test-ratio 0.15`). A recording is never put in two splits. For the command above that is 210 / 45 / 45 speech files and 70 / 15 / 15 noise files.
3. Copy each file into its split folder.
4. Join each split into one raw PCM file.
5. `dump_features` (the built RNNoise program) cuts random 20 s mixes from the train PCM and the val PCM. `--train-sequences 1000` is 5.56 h of training mixtures. `--val-sequences 100` is 0.56 h, used only for `val_loss`. Test gets no feature file. The same speech is reused with a new noise crop and a new level, so the feature hours can be longer than the source audio.
6. For every val and test speech file, mix one noise from the same split at 0, 5, 10, and 15 dB. With 45 speech files that is 180 clean/noisy pairs in val and 180 in test.

`--split-by` stays `file` for this download, because all 300 utterances are one speaker. `--split-by speaker` is for names like `tef_01033_0001.wav`, where the whole voice must stay in one split. Noise is always split by file.

### 1.4 What the build writes

```text
data/dataset/online_300/
  manifest.csv                 every source file, its split, its speaker, its duration
  dataset.json                 the arguments, the counts, and the feature sizes
  train/speech/  train/noise/  210 speech files, 70 noise files
  val/speech/    val/noise/    45 speech files, 15 noise files
  test/speech/   test/noise/   45 speech files, 15 noise files
  pcm/                         raw 48 kHz audio that dump_features reads
  features/train.f32           1,000 sequences of 20 s (5.56 h). Training reads this
  features/val.f32             100 sequences of 20 s (0.56 h). val_loss reads this
  val/mixes/  val/mixes.csv    180 clean/noisy pairs. PESQ and the other scores read this
  test/mixes/ test/mixes.csv   180 clean/noisy pairs. Used only after training
```

One feature sequence is 2,000 frames of 98 floats (65 input features, 32 target band gains, 1 voice-activity label). `train.f32` for 1,000 sequences is 784 MB.

`manifest.csv` columns: `kind,split,name,speaker,file,source,duration_s`.

`mixes.csv` columns: `id,clean,noisy,snr_db,speech_source,noise_source,duration_s`.

### 1.5 Build arguments

| Argument | Default | What it does |
| --- | --- | --- |
| `--speech-dir` | required | clean speech folder. Repeat the flag to add another folder |
| `--noise-dir` | required | noise-only folder. Repeat the flag to add another folder |
| `--out` | required | dataset folder to create |
| `--fg-noise-dir` | none | optional short transient noises (claps, keyboard). Training only |
| `--val-ratio` | 0.15 | fraction of the files (or speakers) put in val |
| `--test-ratio` | 0.15 | fraction put in test. The rest is train. Val plus test must leave at least one file for train |
| `--seed` | 1234 | same seed and same files give the same split every time |
| `--split-by` | `file` | `file` splits recordings. `speaker` keeps a whole voice in one split, read from names like `tef_01033_0001.wav`. Each letter group (`tef`, `tem`) is split on its own |
| `--train-sequences` | 1000 | how many 20 s training mixtures go into `features/train.f32` |
| `--val-sequences` | 100 | how many 20 s mixtures go into `features/val.f32`. `0` skips that file |
| `--mix-snrs` | 0 5 10 15 | levels, in dB, of the val and test pairs. One pair per speech file per level |
| `--rir-list` | none | text file of room-impulse-response paths, one per line. The 300-file command does not use it, so the mixes are dry speech plus noise |
| `--jobs` | up to 8 | how many `dump_features` processes run at once |
| `--skip-features` | off | do the split, the copies, and the pairs, and skip the `.f32` files |
| `--overwrite` | off | delete an existing `--out` folder and build it again |
| `--rnnoise-dir` | `rnnoise/` | folder that contains the built `dump_features` program |

Accepted audio: `.wav .flac .mp3 .ogg .m4a .aac .opus .webm .wma`, including files in sub-folders. Raw PCM (`.sw`, `.raw`) is not read as speech or noise. The download script converts its own `.sw` file into wavs before the build sees them.

### 1.6 What ML-Studio receives

Training does not take the raw folders. It takes the finished dataset:

```bash
python3 scripts/train.py --dataset data/dataset/online_300 --output runs/<name> ...
```

`--dataset` finds three paths on its own:

| Path | Used for |
| --- | --- |
| `features/train.f32` | the training step |
| `features/val.f32` | `val_loss` |
| `val/mixes.csv` | PESQ, STOI, SI-SDR, fwSegSNR, which pick `best.pth` |

`test/mixes/` is not read during training. Inference scores it afterwards. Section 1.7 is the folder it needs.

### 1.7 What `infer.py` needs

`infer.py` does not read `features/`, `pcm/`, `manifest.csv`, or `mixes.csv`. It reads audio files only. The build already lays the test set out in the shape it expects.

```text
data/dataset/online_300/test/mixes/
  noisy/   the files to denoise. One wav per pair. This is --input
  clean/   the matching reference, same file name. This is --clean-dir
```

```bash
DS=data/dataset/online_300
python3 scripts/infer.py --model runs/<name>/checkpoints/best.pth \
  --input $DS/test/mixes/noisy --clean-dir $DS/test/mixes/clean \
  --output outputs/<name>_best --metrics pesq,stoi,si_sdr,fwsegsnr --plots
```

| Rule | What it means |
| --- | --- |
| `--input` is the noisy folder | every audio file directly in that folder is denoised. Sub-folders are skipped unless you pass `--recursive` |
| `--clean-dir` is the clean folder | a score is computed only when a clean file has the same name. `arctic_a0001.wav` in `noisy/` matches `arctic_a0001.wav` in `clean/` |
| Same names, not the CSV | `test/mixes.csv` is not read. The file name is the link between the two sides |
| One file is enough | `--input noisy.wav --output denoised.wav` denoises that file. Scores still need `--clean-dir` and `--metrics` |
| Accepted types | `.wav .flac .mp3 .ogg .m4a .aac .opus .webm .wma`, any sample rate, mono or stereo. The output is 48 kHz mono wav unless you pass `--keep-input-rate` |
| No clean file | the file is still denoised and written. PESQ, STOI, SI-SDR, and fwSegSNR are skipped for it, because each of them needs the clean reference |

Do not pass `--input test/mixes`. That folder holds `clean/` and `noisy/` as sub-folders, so without `--recursive` nothing is found, and with `--recursive` the clean files would be denoised too. Point `--input` at `test/mixes/noisy` and `--clean-dir` at `test/mixes/clean`.

The same shape works for a hand-made set: one folder of noisy files, one folder of clean files, matching names. It does not have to be a dataset built by this dashboard.

### 1.8 Which splits to keep

`--val-ratio` and `--test-ratio` are fractions from 0 to 1. `0.15` is 15% of the files. They are not percentages and not file counts, so `--test-ratio 100` does not mean 100 files. The build treats 100 as "100 times the files" and stops. `--test-ratio 1` also stops, because train must keep at least one speech file and one noise file.

The default, with both ratios left at 0.15, is 70% train, 15% val, 15% test.

**Train and val only.** Pass `--test-ratio 0`. The files that would have gone to test stay in train. `features/train.f32`, `features/val.f32`, and `val/mixes/` are still written. `test/mixes/` is not. Empty `test/speech/` and `test/noise/` folders are created. Training uses the same `--dataset` command. There is no held-out test set, so the number you report is the val pairs, and those pairs are also the ones that pick `best.pth`.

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

**Mostly test, no training features.** A test-only dataset is not a setting. The closest is to turn validation off, put 99% of the files in test, and skip the feature dump:

```bash
python3 scripts/build_dataset.py \
  --speech-dir data/raw/online/speech \
  --noise-dir  data/raw/online/noise \
  --out data/dataset/online_300_test \
  --val-ratio 0 --test-ratio 0.99 \
  --skip-features \
  --jobs 8
```

With 300 speech files and 100 noise files that leaves 3 speech files and 1 noise file in train, nothing in val, and 297 speech files with 99 noise files in test (1,188 pairs at 0, 5, 10, and 15 dB). No `train.f32` and no `val.f32`. Score `test/mixes/noisy` against `test/mixes/clean` as in section 1.7. The leftover train files are not in that test set.

**What training reads.** `train.py --dataset <folder>` uses `features/train.f32`, `features/val.f32`, and `val/mixes.csv`. It does not read the raw download folders and it does not read `test/`.
