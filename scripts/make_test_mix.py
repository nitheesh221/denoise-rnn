#!/usr/bin/env python3
"""Build aligned clean/noisy WAV pairs from held-out speech and noise.

Reference metrics need the clean signal and the noisy signal to be the same
length and the same recording. Do not build these pairs from files that were
concatenated into the training PCM.

    python3 scripts/make_test_mix.py clean.wav noise.wav data/test_mixes/clip --snr 0 5 10 15
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is not on PATH. Install it, then rerun this command.")


def load_48k_mono(path: Path) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="rnnoise-mix-") as tmp:
        wav_path = Path(tmp) / "audio.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                "48000",
                str(wav_path),
            ],
            check=True,
        )
        sample_rate, audio = wavfile.read(wav_path)
    if sample_rate != 48000:
        sys.exit(f"expected 48 kHz from ffmpeg, got {sample_rate}")
    audio = np.asarray(audio)
    if audio.ndim != 1:
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float64) / np.iinfo(audio.dtype).max
    else:
        audio = audio.astype(np.float64)
    return audio


def match_length(noise: np.ndarray, length: int) -> np.ndarray:
    if len(noise) == length:
        return noise
    if len(noise) > length:
        return noise[:length]
    repeats = int(np.ceil(length / len(noise)))
    return np.tile(noise, repeats)[:length]


def rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2) + 1e-12))


def write_wav(path: Path, audio: np.ndarray) -> None:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, 48000, pcm)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> tuple[np.ndarray, np.ndarray]:
    noise = match_length(noise, len(speech))
    gain = rms(speech) / rms(noise) / (10 ** (snr_db / 20.0))
    noisy = speech + gain * noise
    peak = float(np.max(np.abs(noisy)))
    scale = 0.89 / peak if peak > 0.89 else 1.0
    return speech * scale, noisy * scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clean", type=Path, help="held-out clean speech file")
    parser.add_argument("noise", type=Path, help="held-out noise file")
    parser.add_argument("output_prefix", type=Path, help="prefix for <prefix>_snr<N>_clean.wav and _noisy.wav")
    parser.add_argument("--snr", type=float, nargs="+", default=[0.0, 5.0, 10.0, 15.0], help="SNR values in dB")
    args = parser.parse_args()

    require_ffmpeg()
    speech = load_48k_mono(args.clean)
    noise = load_48k_mono(args.noise)
    if len(speech) < 480 * 2:
        sys.exit("clean file is shorter than 20 ms after conversion to 48 kHz")
    if len(noise) < 480:
        sys.exit("noise file is shorter than one RNNoise frame")

    for snr_db in args.snr:
        clean, noisy = mix_at_snr(speech, noise, snr_db)
        tag = f"{snr_db:g}".replace("-", "m")
        clean_path = args.output_prefix.parent / f"{args.output_prefix.name}_snr{tag}_clean.wav"
        noisy_path = args.output_prefix.parent / f"{args.output_prefix.name}_snr{tag}_noisy.wav"
        write_wav(clean_path, clean)
        write_wav(noisy_path, noisy)
        print(f"SNR {snr_db:g} dB")
        print(f"  clean {clean_path}")
        print(f"  noisy {noisy_path}")


if __name__ == "__main__":
    main()
