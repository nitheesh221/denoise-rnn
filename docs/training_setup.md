# Training setup

What this repo can do today, checked against the scripts in `scripts/`. Each item says whether it is supported, what it is for, and why it is missing when it is missing.

The data sections describe the dataset `data/dataset/telugu_demand_500_811` (the 811 run): Telugu clean speech, DEMAND noise, split by speaker with `--val-ratio 0.10 --test-ratio 0.10`, `--train-sequences 500`, `--val-sequences 62`.

## Architecture

Supported.

RNNoise is a small recurrent denoiser. Audio is 48 kHz, cut into 10 ms frames. Each frame goes in as 65 features and comes out as 32 band gains plus one voice-activity probability. The network is two 1-D convolutions (65 to 128 to 384) and three GRUs of 384 units, about 2.9 million weights. The released weights are sparse, which keeps the C version fast enough for real time.

The network definition, the loss, and the optimizer are Xiph's. These scripts train and evaluate that same network. They do not define a second model.

## Training data

Supported. For the 811 dataset:

| | Count | Audio |
|---|---|---|
| Speech files | 3,809 | 17,146 s (4.76 h), 39 speakers |
| Noise files | 14 | 4,200 s, one DEMAND environment each |
| Feature sequences (`features/train.f32`) | 500 | 2.78 h of 20 s mixtures |

The 500 sequences are random 20 s mixes drawn from all 39 training speakers and all 14 training noises. The same speech is reused with a new noise crop and a new level each time, so 2.78 h of mixtures comes out of 4.76 h of clean speech.

## Validation data

Supported. Two different validation sets are built, and they are used for different things.

| | Count | Audio | Used for |
|---|---|---|---|
| `features/val.f32` | 62 sequences | 0.34 h | `val_loss` only. A fast GPU pass |
| Clean/noisy pairs (`val/mixes`) | 836 pairs | 1.28 h per side | PESQ, STOI, SI-SDR. This picks `best.pth` when `--select-metric pesq` |

Both come from the same 4 held-out speakers (1,156 s of speech) and 2 held-out noises. The pairs are every validation speech file mixed at 0, 5, 10 and 15 dB. `val.f32` is 62 random 20 s windows from that same audio.

A smaller pair list, `val/mixes_10.csv` (224 pairs, about 0.34 h), was cut by hand so validation would match the 10% size. The build writes the full 836.

## Test data

Supported. The test split is never read during training.

| | Count | Audio |
|---|---|---|
| Speech files | 430 | 2,250 s (0.63 h), 4 speakers |
| Noise files | 2 | 600 s |
| Clean/noisy pairs (`test/mixes`) | 1,720 | 2.50 h per side |

`test/split10` (236 pairs, about 0.34 h) is a hand-made subset for a quick check. The number to report is the full 1,720 pairs. Test has no feature file, because nothing trains on it.

## Data count

Supported. The speaker split was asked for as 80/10/10. Speakers have different amounts of audio, so the hours landed slightly off the round numbers.

| Split | Speakers | Share of speech hours | Feature sequences |
|---|---|---|---|
| Train | 39 | 83.4% | 500 (70% was the target for the sequence count) |
| Val | 4 | 5.6% | 62 |
| Test | 4 | 10.9% | none |

The sequence count is a separate knob from the speaker split. 500 and 62 are the feature windows. 3,809, 209 and 430 are the source files.

## Preprocessing of data

Supported, in `scripts/build_dataset.py`.

1. Decode every file to mono 48 kHz.
2. Split speech by speaker, so a voice is entirely in train, val, or test. Noise is split by file.
3. Concatenate each split into raw PCM.
4. `dump_features` (Xiph's C tool) cuts random 20 s windows, mixes noise at random levels, and writes `train.f32` and `val.f32`.
5. For val and test, mix every speech file with a noise at 0, 5, 10 and 15 dB and write the clean and noisy wav pairs.

Reverberation is supported only if you pass `--rir-list`. The 811 build did not, so the data is noise added to dry speech.

`--val-ratio` and `--test-ratio` are fractions from 0 to 1. `0.10` is 10% of the speakers. They are not percentages and not file counts. `--test-ratio 100` is not 100 files, and `--test-ratio 1` stops, because train must keep at least one speech file and one noise file.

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

There is no grid search, no random search, and no tuning library. One command is one fixed combination: `--lr`, `--batch-size`, `--epochs`, `--lr-decay`, `--gamma`, `--patience`. To try another combination, start another run with a new `--output` folder. The 811 runs do this: one at `--lr 2e-5` with `--batch-size 16`, and the rerun at `--lr 1e-4` with `--batch-size 8`.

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

`scripts/infer.py` denoises a file or a folder and scores it when you pass `--clean-dir` and `--metrics`. It does not read `features/`, `pcm/`, `manifest.csv`, or `mixes.csv`. For the 811 dataset the full test set is `test/mixes/noisy` (`--input`) with clean references of the same file names in `test/mixes/clean` (`--clean-dir`). Point `--input` at `noisy/`, not at `test/mixes`, or the clean files are picked up too. A dataset built with `--test-ratio 0` has no test mixes; score `val/mixes/noisy` against `val/mixes/clean` instead. `scripts/evaluate.py` scores a single clean, noisy, and enhanced trio. `scripts/plot_inference.py --compare` puts two runs side by side.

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
| DNSMOS OVRL | higher | no. Pass `dnsmos`. Needs `onnxruntime` and `models/dnsmos/sig_bak_ovr.onnx`. The column is `dnsmos_ovrl` |

The 811 runs use `pesq,stoi,si_sdr`. PESQ is the slow one, because it runs on the CPU, one file at a time. With `--val-metrics none` only `val_loss` is computed, and the metric plots are skipped because there are no scores to draw.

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
