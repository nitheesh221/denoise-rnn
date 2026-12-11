# Training setup

What this repo can do today, checked against the scripts in `scripts/`. Each item says whether it is supported, what it is for, and why it is missing when it is missing.

The data sections describe the convergence dataset `data/dataset/online_300`. It is CMU Arctic speech and Xiph synthetic noise, built with the commands below. The split is the default 70% train, 15% val, 15% test (`--val-ratio 0.15 --test-ratio 0.15`), `--seed 1234`, `--train-sequences 1000`, `--val-sequences 100`.

## Architecture

Supported.

RNNoise is a small recurrent denoiser. Audio is 48 kHz, cut into 10 ms frames. Each frame goes in as 65 features and comes out as 32 band gains plus one voice-activity probability. The network is two 1-D convolutions (65 to 128 to 384) and three GRUs of 384 units, about 2.9 million weights. The released weights are sparse, which keeps the C version fast enough for real time.

The network definition, the loss, and the optimizer are Xiph's. These scripts train and evaluate that same network. They do not define a second model.

## Training data

Supported. `online_300` is built from the small public download:

```bash
python3 scripts/download_small_dataset.py --root . \
  --speech-count 300 --noise-count 26 --noise-seconds 15

python3 scripts/build_dataset.py \
  --speech-dir data/raw/online/speech \
  --noise-dir  data/raw/online/noise \
  --out data/dataset/online_300 \
  --train-sequences 1000 --val-sequences 100 \
  --seed 1234 \
  --jobs 8
```

| | Count | Audio |
|---|---|---|
| Speech files | 300 | CMU US SLT Arctic, one speaker. The download prints the total seconds |
| Noise files | 26 | 15 s each, 390 s in total, cut from Xiph `synthetic_noise.sw` |
| Feature sequences (`features/train.f32`) | 1,000 | 5.56 h of 20 s mixtures. The file is 784 MB |

The 1,000 sequences are random 20 s mixes drawn from the 210 training speech files and the 18 training noise files. The same speech is reused with a new noise crop and a new level each time. The download cannot make 100 noise clips of 15 s: the noise file is only 400 s, and 26 clips is what fits.

## Validation data

Supported. Two different validation sets are built, and they are used for different things.

| | Count | Audio | Used for |
|---|---|---|---|
| `features/val.f32` | 100 sequences | 0.56 h | `val_loss` only. A fast GPU pass |
| Clean/noisy pairs (`val/mixes`) | 180 pairs | 45 speech files × 4 SNRs | PESQ, STOI, SI-SDR, fwSegSNR. This picks `best.pth` when `--select-metric pesq` |

Both come from the same 45 held-out speech files and 4 held-out noise files (60 s of noise). The pairs are every validation speech file mixed at 0, 5, 10 and 15 dB. `val.f32` is 100 random 20 s windows from that same audio.

## Test data

Supported. The test split is never read during training.

| | Count | Audio |
|---|---|---|
| Speech files | 45 | held out by the file split |
| Noise files | 4 | 60 s |
| Clean/noisy pairs (`test/mixes`) | 180 | 45 speech files × 4 SNRs |

The number to report is those 180 pairs. Test has no feature file, because nothing trains on it. Score `test/mixes/noisy` against `test/mixes/clean`.

## Data count

Supported. The file split is 70/15/15. `--seed 1234` fixes which files land in each split.

| Split | Speech files | Noise files | Feature sequences |
|---|---|---|---|
| Train | 210 | 18 (270 s) | 1,000 |
| Val | 45 | 4 (60 s) | 100 |
| Test | 45 | 4 (60 s) | none |

The sequence count is a separate knob from the file split. 1,000 and 100 are the feature windows. 210, 45 and 45 are the source speech files.

## Preprocessing of data

Supported, in `scripts/build_dataset.py`.

1. Decode every file to mono 48 kHz.
2. Split by file. All 300 utterances are one speaker, so a speaker split would not hold a voice out. Noise is always split by file.
3. Concatenate each split into raw PCM.
4. `dump_features` (Xiph's C tool) cuts random 20 s windows, mixes noise at random levels, and writes `train.f32` and `val.f32`. That program seeds itself from the process id, so a rebuild with the same `--seed 1234` repeats the split and the val/test wavs and writes different feature files.
5. For val and test, mix every speech file with a noise at 0, 5, 10 and 15 dB and write the clean and noisy wav pairs.

Reverberation is supported only if you pass `--rir-list`. The online_300 build did not, so the data is noise added to dry speech.

`--val-ratio` and `--test-ratio` are fractions from 0 to 1. `0.15` is 15% of the files. They are not percentages and not file counts. `--test-ratio 100` is not 100 files, and `--test-ratio 1` stops, because train must keep at least one speech file and one noise file.

Train and val only is `--test-ratio 0`. The would-be test files stay in train, `test/mixes/` is not written, and the val pairs are the only score. A test-only dataset is not a setting. `--val-ratio 0 --test-ratio 0.99 --skip-features` puts 99% of the files in test and skips `train.f32` and `val.f32`.

The download script only writes `data/raw/online/speech` and `data/raw/online/noise`. Those two folders are `--speech-dir` and `--noise-dir`. Training then reads `features/train.f32`, `features/val.f32`, and `val/mixes.csv` from the finished dataset. It does not read the raw folders and it does not read `test/`.

## GPU selection

Supported. `--gpus` takes `0`, `0,1`, `all`, `cpu`, or `auto`. `auto` uses every visible GPU, and the CPU when there is no GPU.

## Multi-GPU support

Supported. With more than one GPU the run uses PyTorch DistributedDataParallel over NCCL. The batch is split across GPUs, and the last incomplete batch is dropped. Validation, checkpoint saving, and the plots run on GPU 0. The other GPU waits during validation, which is why it can show as busy while only GPU 0 is scoring.

## Base model selection

Supported. `--init` chooses the starting weights.

| Value | Meaning |
|---|---|
| `pretrained` | Xiph's released model, `rnnoise10Gb_15.pth`. This is the default and the right start for fine-tuning |
| a path to a `.pth` | continue from one of your own checkpoints |
| `none` | random weights, training from scratch |

## Training method (GRPO, SFT, etc.)

Partly supported.

The method that exists is supervised fine-tuning. Each frame has a target: 32 band gains and a voice-activity label. The loss is a perceptual gain loss plus a small voice-activity loss, optimized with AdamW and a decaying learning rate. That is the whole training method.

GRPO is not supported. GRPO is a reinforcement-learning method for language models that scores generated text with a reward. This network does not generate text and has no reward model, so there is nothing for GRPO to train.

SFT in the language-model sense (training on prompt and answer text) is not supported, for the same reason. The supervised fine-tuning here is on audio features, not on text.

## Hyperparameter tuning

Not supported as a search.

There is no grid search, no random search, and no tuning library. One command is one fixed combination: `--lr`, `--batch-size`, `--epochs`, `--lr-decay`, `--gamma`, `--patience`. To try another combination, start another run with a new `--output` folder. The online_300 convergence run is `--dataset data/dataset/online_300 --output runs/online_300_lr1e5 --gpus all --epochs 10 --batch-size 16 --lr 1e-5 --val-metrics pesq,stoi,si_sdr,fwsegsnr --select-metric pesq --top-n 3 --last-n 2 --seed 42`.

## Framework used

Supported.

| Piece | Framework |
|---|---|
| Training, features, checkpoints | PyTorch |
| Multi-GPU | PyTorch DistributedDataParallel, NCCL |
| Features and denoising | Xiph RNNoise, C |
| Metrics | `pesq`, `pystoi`, SI-SDR and fwSegSNR in NumPy |
| Plots | Matplotlib, written into HTML reports |

## PEFT training

Not supported.

There is no LoRA, no adapter, and no frozen-layer option. Every run updates all of the weights. The network is about 2.9 million weights, small enough to fine-tune in full on one GPU. The C export also expects the full RNNoise weight layout, so an adapter would not load in the real-time denoiser without a separate export path.

Different PEFT approaches and a sweep of hyperparameter combinations are therefore not available. Each combination you want is a separate `train.py` command.

## Checkpoints

Supported.

| Flag | What is kept |
|---|---|
| `--top-n N` | the N best epochs by `--select-metric`, in `checkpoints/`. `best.pth` is rank 1 |
| `--last-n N` | the N most recent epochs, in `checkpoints/last_n/`. `last.pth` is the newest and is the file `--resume` uses |
| `--save-every N` | also keep every Nth epoch. Off by default |

`--select-metric pesq` keeps the epoch with the highest validation PESQ. `--select-metric val_loss` keeps the lowest validation loss. `--patience N` stops the run after N validated epochs with no improvement. The best epoch is kept either way.

Each epoch's time is recorded in `train_log.csv`: `epoch_seconds` for training and `val_seconds` for validation. Add the two columns for the total run time.

## Evaluation of the trained model

Supported, and it runs after training, not during it.

`scripts/infer.py` denoises a file or a folder and scores it when you pass `--clean-dir` and `--metrics`. It does not read `features/`, `pcm/`, `manifest.csv`, or `mixes.csv`. For online_300 the test set is `data/dataset/online_300/test/mixes/noisy` (`--input`) with clean references of the same file names in `test/mixes/clean` (`--clean-dir`), 180 pairs. Point `--input` at `noisy/`, not at `test/mixes`, or the clean files are picked up too. A dataset built with `--test-ratio 0` has no test mixes; score `val/mixes/noisy` against `val/mixes/clean` instead. `scripts/evaluate.py` scores a single clean, noisy, and enhanced trio. `scripts/plot_inference.py --compare` puts two runs side by side.

Compare the trained model with `--model pretrained` on the same pairs. The gain that matters is trained PESQ minus pretrained PESQ.

## Evaluation metrics

Supported. Pass them as a list to `--val-metrics` during training or `--metrics` during inference.

| Metric | Direction | Needs clean audio |
|---|---|---|
| PESQ | higher | yes |
| STOI | higher | yes |
| SI-SDR | higher | yes |
| SI-SDRi | higher | yes, computed as denoised SI-SDR minus noisy SI-SDR |
| fwSegSNR | higher | yes |

The online_300 run uses `pesq,stoi,si_sdr,fwsegsnr`. PESQ is the slow one, because it runs on the CPU, one file at a time. With `--val-metrics none` only `val_loss` is computed, and the metric plots are skipped because there are no scores to draw.

## Distribution strategies

Partly supported.

Data parallelism across GPUs is supported, through DistributedDataParallel. That is the right strategy here: the model fits on one GPU, and extra GPUs split the batch.

FSDP, DeepSpeed, ZeRO, pipeline parallelism, and tensor parallelism are not supported. They exist to spread a model that does not fit on one GPU. This model is 2.9 million weights, so splitting it across devices would add communication and not speed it up.

## Visualization for analysis (RCA)

Supported. Reports are HTML files with the plots embedded.

| Report | Written by | What it shows |
|---|---|---|
| `runs/<run>/analysis/train_report.html` | `train.py`, at the end | loss curves, validation metrics per epoch, learning rate and time, metrics by input SNR, per-file change |
| `outputs/<run>/analysis/inference_report.html` | `infer.py --plots` | waveform and spectrogram of the best and worst files, per-file metrics, metrics by SNR |
| `outputs/<name>/compare_report.html` | `plot_inference.py --compare` | noisy input, pretrained, and trained side by side, mean of each metric |

The three training plots that need audio scores are skipped when `--val-metrics none`, and the report says so. The loss and learning-rate plots are drawn either way.

## Model conversion

Supported.

A `.pth` file cannot denoise audio by itself. `scripts/rnnoise_tools.py` exports it to quantized C (`rnnoise_data.c` and `rnnoise_data.h`) with Xiph's `dump_rnnoise_weights.py --quantize`, then compiles that with the RNNoise library into a small denoiser. Inference does this automatically, and so does validation when audio metrics are on. The export is cached per checkpoint, so the compile happens once per checkpoint.

## How to read the metrics

Denoising has no accuracy. A quiz answer is right or wrong. A denoised file is only better or worse than another file. Each metric asks one question about the sound. Read them from the top of this list to the bottom. The first four are the ones to put in a report. The numbers in the example table are a classroom example, not a result from `online_300`.

```mermaid
flowchart TD
    A["Same test files for every model"] --> B["1. PESQ: does it sound better?"]
    B --> C["2. STOI: are the words still clear?"]
    C --> D["3. SI-SDRi: did denoising help, in dB?"]
    D --> E["4. fwSegSNR: is the noise gone from the speech bands?"]
    E --> F["Keep the model only if these four are higher"]
```

All four need the clean recording. The metric code resamples the audio to 16 kHz and lines the files up in time before it scores them.

### 1. PESQ

PESQ is the first number to look at. It is also the number that chooses `best.pth` when training uses `--select-metric pesq`.

Think of a careful listener with a score sheet. The listener hears the clean speech and the denoised speech and writes a mark for how close they sound. PESQ is a computer version of that listener. It follows an international standard, ITU-T P.862.2, the wideband version.

The mark runs from 1.0 to 4.5. A 1 sounds badly damaged. A 4.5 sounds almost identical to the clean speech. Higher is better.

PESQ pays attention to the things people notice: muffled speech, chirps and musical noise left behind by the denoiser, and missing consonants. Compare the mean PESQ of two models on the same files. The higher mean is the better sounding model on that test.

### 2. STOI

STOI asks a different question: can you still make out the words?

It cuts the clean speech and the denoised speech into bands, the way the ear splits sound by pitch. In each short window, about a third of a second, it checks whether the loudness of each band rises and falls together. If the shapes match, the words are intelligible. If the denoiser has smeared the speech, the shapes no longer match and the score falls.

The score runs from 0 to 1. Higher is better. Near 1, the words match the clean speech. Near 0, they do not.

Read STOI right after PESQ. PESQ can rise because the noise got quieter, while STOI falls because the words got blurry. When that happens, listen to the file before you keep the model.

### 3. SI-SDRi

SI-SDR starts with a picture. Take the clean speech and stretch its volume until it matches the denoised file as closely as possible. The part that matches is the speech you kept. Everything else is error: leftover noise and distortion. The score is

`10 × log10(energy of the matching speech ÷ energy of the error)`

and the unit is decibels (dB). A bigger positive number means more of the file is the clean speech and less of it is junk. Turning the volume knob does not change the score, because the stretch already removed the volume difference.

A quiet, almost clean input can already have a high SI-SDR. A very noisy input starts low. So the raw SI-SDR mostly tells you how noisy the input was. SI-SDRi removes that. It is

`SI-SDR of the denoised file − SI-SDR of the noisy input`

on the same clean reference.

- A positive SI-SDRi means denoising helped.
- Zero means the output is no better than the noisy input.
- A negative SI-SDRi means the output is worse than doing nothing.

When you compare two models, use SI-SDRi. Use the raw SI-SDR only when you want the absolute level of one file.

### 4. fwSegSNR

fwSegSNR looks at noise the way RNNoise does: in small time slices and in hearing bands.

The name is frequency-weighted segmental SNR. "Segmental" means the file is cut into slices of about 30 milliseconds. "Frequency" means each slice is split into 25 hearing bands. In every band the score is the signal-to-noise ratio of the clean speech against the difference between clean and denoised. Bands that carry speech count more than bands that are almost silent. Each slice is limited to the range −10 dB to 35 dB, then the slices are averaged.

Higher is better. A higher fwSegSNR means less noise is sitting on top of the speech bands. It can move differently from PESQ: PESQ also punishes muffling and strange artifacts, while fwSegSNR is mainly about leftover noise in the bands.

### 5. SI-SDR

This is the measurement inside SI-SDRi, before the subtraction. It is in the same decibel picture as section 3. Keep it in the table so a reader can see the level of the noisy input and the level of the output. The comparison between models is SI-SDRi, which is priority 3.

### 6. val_loss

`val_loss` is the training error on the validation feature sequences. Lower is better. It is computed from the network's band gains, not by listening to a wav file. It tells you whether training is still learning. It does not tell you whether a person would prefer the audio. Leave it out of the quality report.

`train_loss` is the same error on the training sequences. It can keep falling after the audio scores have stopped improving. That is a sign the model is memorizing the training mixtures.

### A classroom example

These numbers are invented so the arithmetic is easy to see. They are not the `online_300` result.

| | PESQ | STOI | SI-SDR (dB) | SI-SDRi (dB) | fwSegSNR (dB) |
|---|---|---|---|---|---|
| Noisy input | 1.60 | 0.82 | 5.0 | 0 | 6.0 |
| Pretrained model | 2.20 | 0.90 | 10.0 | 5.0 | 11.0 |
| Trained model | 2.35 | 0.91 | 11.2 | 6.2 | 12.1 |

SI-SDRi of the trained model is `11.2 − 5.0 = 6.2`. SI-SDRi of the pretrained model is `10.0 − 5.0 = 5.0`. The trained model is ahead on every reported score: PESQ 2.35 against 2.20, STOI 0.91 against 0.90, SI-SDRi 6.2 against 5.0, fwSegSNR 12.1 against 11.0.

A second, worse outcome looks like this. PESQ rises from 2.20 to 2.40, STOI falls from 0.90 to 0.84, and SI-SDRi is negative. The noise meter improved and the words got worse. Do not keep that checkpoint just because PESQ went up.

### Where the numbers are written

| Place | What you open |
|---|---|
| During training | `runs/<run>/train_log.csv` has the mean of each metric each epoch. `val_metrics_per_file.csv` has one row per file |
| After inference | `<output>/inference.csv` has one row per file. Columns ending in `_input` are the noisy file. `si_sdri` is already the subtraction |
| The comparison page | `outputs/<name>/compare_report.html` puts the noisy input, the pretrained model, and the trained model side by side |

On `online_300`, both models must be scored on the same 180 test pairs, `test/mixes/noisy` against `test/mixes/clean`. A higher score on a different set of files is not a comparison.
