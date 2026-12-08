#!/usr/bin/env python3
"""Download a small public speech-and-noise set for a first RNNoise run.

Writes raw (unsplit) clips that build_dataset.py later splits:

  data/raw/online/speech/arctic_aNNNN.wav   CMU US SLT Arctic, 16 kHz
  data/raw/online/noise/synthetic_NNN.wav   Xiph synthetic_noise.sw, 48 kHz

Archives are cached in data/downloads/ and reused on the next run.

    python3 scripts/download_small_dataset.py --root /shared/ajay/rnnoise_train
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
import wave
from pathlib import Path

SPEECH_URL = "http://www.festvox.org/cmu_arctic/cmu_arctic/packed/cmu_us_slt_arctic-0.95-release.tar.bz2"
NOISE_URL = "https://media.xiph.org/rnnoise/data/synthetic_noise.sw"
NOISE_RATE = 48000
NOISE_WIDTH = 2


def download(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"already downloaded {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    print(f"downloading {url}")
    last = [-1]

    def report(block: int, block_size: int, total: int) -> None:
        if total <= 0:
            return
        percent = min(100, int(block * block_size * 100 / total))
        if percent // 10 != last[0]:
            last[0] = percent // 10
            print(f"  {dest.name}: {percent}% of {total / 1e6:.1f} MB", flush=True)

    urllib.request.urlretrieve(url, partial, report)
    partial.replace(dest)


def extract_arctic(archive: Path, extract_dir: Path) -> list[Path]:
    wav_dir = extract_dir / "cmu_us_slt_arctic" / "wav"
    if not wav_dir.is_dir():
        print(f"extracting {archive}")
        with tarfile.open(archive, "r:bz2") as tar:
            try:
                tar.extractall(extract_dir, filter="data")
            except TypeError:
                tar.extractall(extract_dir)
    wavs = sorted(wav_dir.glob("*.wav"))
    if not wavs:
        sys.exit(f"no wav files found under {wav_dir}")
    return wavs


def reset_dir(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.wav"):
        old.unlink()


def seconds(folder: Path) -> float:
    total = 0.0
    for path in folder.glob("*.wav"):
        with wave.open(str(path)) as handle:
            total += handle.getnframes() / handle.getframerate()
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="the rnnoise_train folder")
    parser.add_argument("--speech-count", type=int, default=30, help="Arctic utterances to keep (default 30)")
    parser.add_argument("--noise-count", type=int, default=25, help="noise clips to cut (default 25)")
    parser.add_argument("--noise-seconds", type=float, default=15.0, help="length of each noise clip (default 15)")
    args = parser.parse_args()

    data = args.root / "data"
    downloads = data / "downloads"
    speech_dir = data / "raw" / "online" / "speech"
    noise_dir = data / "raw" / "online" / "noise"

    archive = downloads / "cmu_us_slt_arctic-0.95-release.tar.bz2"
    noise_raw = downloads / "synthetic_noise.sw"
    download(SPEECH_URL, archive)
    download(NOISE_URL, noise_raw)

    wavs = extract_arctic(archive, downloads / "arctic")
    if len(wavs) < args.speech_count:
        sys.exit(f"the archive has {len(wavs)} utterances, fewer than --speech-count {args.speech_count}")
    reset_dir(speech_dir)
    for src in wavs[: args.speech_count]:
        shutil.copy2(src, speech_dir / src.name)

    chunk = int(NOISE_RATE * args.noise_seconds) * NOISE_WIDTH
    raw = noise_raw.read_bytes()
    available = len(raw) // chunk
    if available < args.noise_count:
        sys.exit(f"synthetic_noise.sw holds {available} clips of {args.noise_seconds:g} s, fewer than --noise-count {args.noise_count}")
    reset_dir(noise_dir)
    for index in range(args.noise_count):
        with wave.open(str(noise_dir / f"synthetic_{index:03d}.wav"), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(NOISE_WIDTH)
            handle.setframerate(NOISE_RATE)
            handle.writeframes(raw[index * chunk : (index + 1) * chunk])

    print()
    print(f"speech: {args.speech_count} files, {seconds(speech_dir):.1f} s -> {speech_dir}")
    print(f"noise:  {args.noise_count} files, {seconds(noise_dir):.1f} s -> {noise_dir}")
    print("Next: python scripts/build_dataset.py (see README, section 4).")


if __name__ == "__main__":
    main()
