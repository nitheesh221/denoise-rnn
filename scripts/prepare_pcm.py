#!/usr/bin/env python3
"""Concatenate local audio into one 48 kHz, 16-bit, mono, little-endian PCM file.

RNNoise training and the demo both require raw PCM, not WAV. Run this once
on the clean-speech folder and once on each noise folder.

    python3 scripts/prepare_pcm.py data/train/speech data/prepared/speech.pcm
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".m4a",
    ".aac",
    ".opus",
    ".webm",
    ".wma",
}

SAMPLE_RATE = 48000
BYTES_PER_SAMPLE = 2


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is not on PATH. Install it, then rerun this command.")


def list_audio(folder: Path) -> list[Path]:
    files = [
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    ]
    return sorted(files)


def convert_one(src: Path, dst: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="folder of clean speech or noise files")
    parser.add_argument("output_pcm", type=Path, help="concatenated raw PCM file to write")
    args = parser.parse_args()

    require_ffmpeg()
    if not args.input_dir.is_dir():
        sys.exit(f"input folder does not exist: {args.input_dir}")

    files = list_audio(args.input_dir)
    if not files:
        sys.exit(
            f"no audio files in {args.input_dir}. "
            f"Supported types: {', '.join(sorted(AUDIO_EXTENSIONS))}"
        )

    args.output_pcm.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rnnoise-pcm-") as tmp:
        tmp_dir = Path(tmp)
        with args.output_pcm.open("wb") as out:
            for index, src in enumerate(files, start=1):
                piece = tmp_dir / f"{index:05d}.pcm"
                print(f"[{index}/{len(files)}] {src}")
                convert_one(src, piece)
                out.write(piece.read_bytes())

    nbytes = args.output_pcm.stat().st_size
    seconds = nbytes / (SAMPLE_RATE * BYTES_PER_SAMPLE)
    print(
        f"wrote {args.output_pcm}  ({nbytes} bytes, {seconds:.1f} s, "
        f"{SAMPLE_RATE} Hz mono s16le)"
    )
    if seconds < 20:
        print(
            "warning: dump_features reads 20-second windows. "
            "Shorter audio is padded with silence inside those windows. "
            "Add more files before a real training run."
        )


if __name__ == "__main__":
    main()
