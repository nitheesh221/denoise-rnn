#!/usr/bin/env python3
"""Turn folders of clean speech and noise into an RNNoise training dataset.

Splits files (not audio segments) into train / val / test with a fixed seed,
so no recording appears in two splits. With --split-by speaker, whole speakers
are split instead (speaker ids come from names like tef_01033_0001.wav), so
val and test voices never appear in training. Then writes:

  <out>/manifest.csv          every source file, its split, its duration
  <out>/dataset.json          counts, durations, arguments, feature sizes
  <out>/{train,val,test}/     copies of the split files
  <out>/pcm/                  48 kHz raw PCM used by dump_features
  <out>/features/train.f32    training features
  <out>/features/val.f32      validation features (validation loss)
  <out>/{val,test}/mixes/     clean/noisy wav pairs with the same file name,
                              plus mixes.csv (validation metrics, testing)

    python3 scripts/build_dataset.py \\
        --speech-dir data/raw/online/speech --noise-dir data/raw/online/noise \\
        --out data/dataset/online_v1 --train-sequences 1000 --val-sequences 100
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rnnoise_tools as rt  # noqa: E402

SPLITS = ("train", "val", "test")
SEQUENCE_FRAMES = 2000
FEATURE_DIM = 98
SEQUENCE_SECONDS = SEQUENCE_FRAMES * rt.FRAME_SIZE / rt.SAMPLE_RATE
MIN_PCM_SECONDS = SEQUENCE_SECONDS + 1.0


def split_counts(n: int, val_ratio: float, test_ratio: float) -> tuple[int, int, int]:
    n_val = int(round(n * val_ratio))
    n_test = int(round(n * test_ratio))
    if n >= 3:
        if val_ratio > 0:
            n_val = max(n_val, 1)
        if test_ratio > 0:
            n_test = max(n_test, 1)
    if n - n_val - n_test < 1:
        raise SystemExit(
            f"only {n} files: not enough for val ratio {val_ratio} and test ratio {test_ratio}. "
            "Add files or lower --val-ratio / --test-ratio."
        )
    return n - n_val - n_test, n_val, n_test


def gather(dirs: list[Path], kind: str) -> list[Path]:
    files: list[Path] = []
    for folder in dirs:
        folder = folder.resolve()
        if not folder.is_dir():
            raise SystemExit(f"{kind} folder does not exist: {folder}")
        found = rt.list_audio(folder)
        if not found:
            raise SystemExit(f"no audio files in {kind} folder {folder}")
        files.extend(found)
    return files


def split_files(files: list[Path], val_ratio: float, test_ratio: float, seed: int) -> dict[str, list[Path]]:
    order = sorted(files, key=lambda p: str(p))
    random.Random(seed).shuffle(order)
    n_train, n_val, _ = split_counts(len(order), val_ratio, test_ratio)
    return {
        "train": sorted(order[:n_train]),
        "val": sorted(order[n_train : n_train + n_val]),
        "test": sorted(order[n_train + n_val :]),
    }


SPEAKER_PATTERN = re.compile(r"^([A-Za-z]+)_(\d+)_\d+$")


def speaker_of(path: Path) -> tuple[str, str]:
    """(group, speaker) from names like tef_01033_00007107192: group 'tef', speaker 'tef_01033'.

    A name that does not match counts as its own speaker, so it behaves like the split by file.
    """
    match = SPEAKER_PATTERN.match(path.stem)
    if match:
        return match.group(1), f"{match.group(1)}_{match.group(2)}"
    return "", path.stem


def group_counts(n: int, val_ratio: float, test_ratio: float) -> tuple[int, int]:
    n_val, n_test = int(round(n * val_ratio)), int(round(n * test_ratio))
    if n >= 3:
        n_val = max(n_val, 1) if val_ratio > 0 else n_val
        n_test = max(n_test, 1) if test_ratio > 0 else n_test
    while n - n_val - n_test < 1 and n_val + n_test > 0:
        if n_val >= n_test:
            n_val -= 1
        else:
            n_test -= 1
    return n_val, n_test


def split_speakers(files: list[Path], val_ratio: float, test_ratio: float, seed: int) -> dict[str, list[Path]]:
    """Whole speakers go to one split. Each group (for example male and female) is split on its own,
    so every split gets speakers of every group that has enough speakers."""
    speakers: dict[str, list[Path]] = {}
    groups: dict[str, list[str]] = {}
    for path in sorted(files, key=str):
        group, speaker = speaker_of(path)
        if speaker not in speakers:
            groups.setdefault(group, []).append(speaker)
        speakers.setdefault(speaker, []).append(path)
    rng = random.Random(seed)
    chosen: dict[str, list[str]] = {name: [] for name in SPLITS}
    for group in sorted(groups):
        names = sorted(groups[group])
        rng.shuffle(names)
        n_val, n_test = group_counts(len(names), val_ratio, test_ratio)
        n_train = len(names) - n_val - n_test
        chosen["train"] += names[:n_train]
        chosen["val"] += names[n_train : n_train + n_val]
        chosen["test"] += names[n_train + n_val :]
    return {split: sorted(path for name in names for path in speakers[name]) for split, names in chosen.items()}


def unique_name(path: Path, used: set[str]) -> str:
    name = path.stem
    candidate = name
    index = 1
    while candidate in used:
        index += 1
        candidate = f"{name}_{index}"
    used.add(candidate)
    return candidate


def write_pcm(audios: list[np.ndarray], path: Path, min_seconds: float) -> tuple[float, float, bool]:
    signal = np.concatenate(audios) if audios else np.zeros(0)
    raw_seconds = len(signal) / rt.SAMPLE_RATE
    tiled = False
    need = int(min_seconds * rt.SAMPLE_RATE)
    if 0 < len(signal) < need:
        signal = np.tile(signal, -(-need // len(signal)))[:need]
        tiled = True
    path.parent.mkdir(parents=True, exist_ok=True)
    rt.to_int16(signal).tofile(path)
    return raw_seconds, len(signal) / rt.SAMPLE_RATE, tiled


def dump_features(dump_bin: Path, speech: Path, noise: Path, fg: Path, out: Path, count: int, jobs: int, rir_list: Path | None) -> None:
    jobs = max(1, min(jobs, count))
    per_job = [count // jobs + (1 if i < count % jobs else 0) for i in range(jobs)]
    parts = [out.with_name(f"{out.stem}.part{i}{out.suffix}") for i in range(jobs)]
    procs = []
    print(f"dumping {count} sequences into {out} with {jobs} process(es)")
    start = time.time()
    for part, n in zip(parts, per_job):
        cmd = [str(dump_bin)]
        if rir_list is not None:
            cmd += ["-rir_list", str(rir_list)]
        cmd += [str(speech), str(noise), str(fg), str(part), str(n)]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    for proc in procs:
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise SystemExit(f"dump_features failed: {err.decode(errors='replace')}")
    with out.open("wb") as handle:
        for part in parts:
            with part.open("rb") as src:
                shutil.copyfileobj(src, handle, 1 << 24)
            part.unlink()
    expected = count * SEQUENCE_FRAMES * FEATURE_DIM * 4
    actual = out.stat().st_size
    if actual != expected:
        raise SystemExit(f"{out} is {actual} bytes, expected {expected}")
    print(f"  wrote {out} ({actual / 1e6:.1f} MB) in {time.time() - start:.1f} s")


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if len(noise) >= len(clean):
        offset = int(rng.integers(0, len(noise) - len(clean) + 1))
        noise = noise[offset : offset + len(clean)]
    else:
        noise = np.tile(noise, -(-len(clean) // len(noise)))[: len(clean)]
    clean_rms = np.sqrt(np.mean(clean ** 2) + 1e-12)
    noise_rms = np.sqrt(np.mean(noise ** 2) + 1e-12)
    noisy = clean + noise * (clean_rms / noise_rms) / (10 ** (snr_db / 20.0))
    peak = float(np.max(np.abs(noisy))) if len(noisy) else 0.0
    scale = 0.89 / peak if peak > 0.89 else 1.0
    return clean * scale, noisy * scale


def build_mixes(split_dir: Path, speech: list[tuple[str, Path, np.ndarray]], noise: list[tuple[str, Path, np.ndarray]], snrs: list[float], seed: int) -> int:
    mix_dir = split_dir / "mixes"
    shutil.rmtree(mix_dir, ignore_errors=True)
    (mix_dir / "clean").mkdir(parents=True)
    (mix_dir / "noisy").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    rows = []
    for index, (speech_name, speech_src, clean) in enumerate(speech):
        noise_name, noise_src, noise_audio = noise[index % len(noise)]
        for snr in snrs:
            tag = f"{snr:g}".replace("-", "m").replace(".", "p")
            mix_id = f"{speech_name}__{noise_name}__snr{tag}"
            clean_out, noisy_out = mix_at_snr(clean, noise_audio, snr, rng)
            rt.write_wav(mix_dir / "clean" / f"{mix_id}.wav", clean_out)
            rt.write_wav(mix_dir / "noisy" / f"{mix_id}.wav", noisy_out)
            rows.append({
                "id": mix_id,
                "clean": f"mixes/clean/{mix_id}.wav",
                "noisy": f"mixes/noisy/{mix_id}.wav",
                "snr_db": snr,
                "speech_source": str(speech_src),
                "noise_source": str(noise_src),
                "duration_s": round(len(clean) / rt.SAMPLE_RATE, 3),
            })
    with (split_dir / "mixes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speech-dir", type=Path, action="append", required=True, help="clean speech folder (repeatable)")
    parser.add_argument("--noise-dir", type=Path, action="append", required=True, help="noise-only folder (repeatable)")
    parser.add_argument("--fg-noise-dir", type=Path, action="append", default=[], help="optional transient-noise folder (repeatable)")
    parser.add_argument("--out", type=Path, required=True, help="dataset folder to create, e.g. data/dataset/online_v1")
    parser.add_argument("--rnnoise-dir", type=Path, default=rt.default_rnnoise_dir())
    parser.add_argument("--val-ratio", type=float, default=0.15, help="fraction of files for validation (default 0.15)")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="fraction of files for test (default 0.15)")
    parser.add_argument("--seed", type=int, default=1234, help="split and mix seed (default 1234)")
    parser.add_argument("--split-by", choices=["file", "speaker"], default="file",
                        help="how speech is split: 'file' (default) or 'speaker' (whole speakers, from names like tef_01033_0001.wav, "
                             "each group such as male and female split on its own). Noise is always split by file")
    parser.add_argument("--train-sequences", type=int, default=1000, help="20 s training mixtures to dump (default 1000)")
    parser.add_argument("--val-sequences", type=int, default=100, help="20 s validation mixtures to dump (default 100, 0 to skip)")
    parser.add_argument("--mix-snrs", type=float, nargs="+", default=[0.0, 5.0, 10.0, 15.0], help="SNRs in dB for val/test mixes")
    parser.add_argument("--rir-list", type=Path, default=None, help="optional list of RIR files for reverberation")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="parallel dump_features processes")
    parser.add_argument("--skip-features", action="store_true", help="only split, convert, and mix")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing dataset folder")
    args = parser.parse_args()

    rt.require_ffmpeg()
    rnnoise_dir = rt.check_rnnoise_dir(args.rnnoise_dir)
    dump_bin = rnnoise_dir / "dump_features"
    if not args.skip_features and not dump_bin.is_file():
        sys.exit(f"{dump_bin} not found. Build RNNoise first (./autogen.sh && ./configure && make).")

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            sys.exit(f"{out} already exists. Pick a new --out name or pass --overwrite.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    sources = {
        "speech": (split_speakers if args.split_by == "speaker" else split_files)(gather(args.speech_dir, "speech"), args.val_ratio, args.test_ratio, args.seed),
        "noise": split_files(gather(args.noise_dir, "noise"), args.val_ratio, args.test_ratio, args.seed + 1),
    }
    if args.fg_noise_dir:
        fg_files = gather(args.fg_noise_dir, "foreground noise")
        sources["fg_noise"] = {"train": sorted(fg_files), "val": [], "test": []}

    manifest_rows = []
    loaded: dict[str, dict[str, list[tuple[str, Path, np.ndarray]]]] = {}
    for kind, splits in sources.items():
        loaded[kind] = {}
        for split in SPLITS:
            dest = out / split / kind
            dest.mkdir(parents=True, exist_ok=True)
            used: set[str] = set()
            items = []
            for src in splits[split]:
                name = unique_name(src, used)
                audio = rt.load_audio(src)
                if len(audio) < rt.FRAME_SIZE * 2:
                    print(f"skipping {src}: shorter than 20 ms")
                    continue
                rt.write_wav(dest / f"{name}.wav", audio)
                items.append((name, src, audio))
                manifest_rows.append({
                    "kind": kind, "split": split, "name": name, "speaker": speaker_of(src)[1] if kind == "speech" else "",
                    "file": f"{split}/{kind}/{name}.wav", "source": str(src),
                    "duration_s": round(len(audio) / rt.SAMPLE_RATE, 3),
                })
            loaded[kind][split] = items
            if items:
                who = f"  {len({speaker_of(src)[1] for _, src, _ in items})} speakers" if kind == "speech" and args.split_by == "speaker" else ""
                print(f"{split:5s} {kind:8s} {len(items):4d} files  {sum(len(a) for _, _, a in items) / rt.SAMPLE_RATE:8.1f} s{who}")

    for kind in ("speech", "noise"):
        for split in ("train", "val") if args.val_ratio > 0 else ("train",):
            if not loaded[kind][split]:
                sys.exit(f"the {split} split has no {kind} files. Add files or change the ratios.")

    with (out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["kind", "split", "name", "speaker", "file", "source", "duration_s"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    pcm_dir = out / "pcm"
    pcm_info = {}
    for split in ("train", "val"):
        if not loaded["speech"][split]:
            continue
        for kind in ("speech", "noise"):
            raw, final, tiled = write_pcm([a for _, _, a in loaded[kind][split]], pcm_dir / f"{split}_{kind}.pcm", MIN_PCM_SECONDS)
            pcm_info[f"{split}_{kind}"] = {"seconds": round(raw, 2), "pcm_seconds": round(final, 2), "tiled": tiled}
            if tiled:
                print(f"note: {split} {kind} is {raw:.1f} s; repeated to {final:.1f} s because dump_features reads 20 s windows")
        fg_items = loaded.get("fg_noise", {}).get(split) or []
        fg_path = pcm_dir / f"{split}_fg_noise.pcm"
        if fg_items:
            write_pcm([a for _, _, a in fg_items], fg_path, MIN_PCM_SECONDS)
        else:
            shutil.copy2(pcm_dir / f"{split}_noise.pcm", fg_path)

    mix_counts = {}
    for offset, split in enumerate(("val", "test")):
        if loaded["speech"][split] and loaded["noise"][split]:
            mix_counts[split] = build_mixes(out / split, loaded["speech"][split], loaded["noise"][split], args.mix_snrs, args.seed + 10 + offset)
            print(f"{split}: {mix_counts[split]} clean/noisy pairs in {out / split / 'mixes'}")

    features = {}
    if not args.skip_features:
        feat_dir = out / "features"
        feat_dir.mkdir(exist_ok=True)
        plan = [("train", args.train_sequences)]
        if args.val_sequences > 0 and loaded["speech"]["val"]:
            plan.append(("val", args.val_sequences))
        for split, count in plan:
            path = feat_dir / f"{split}.f32"
            dump_features(
                dump_bin, pcm_dir / f"{split}_speech.pcm", pcm_dir / f"{split}_noise.pcm",
                pcm_dir / f"{split}_fg_noise.pcm", path, count, args.jobs, args.rir_list,
            )
            features[split] = {"path": str(path), "sequences": count, "bytes": path.stat().st_size}

    summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) and v and isinstance(v[0], Path) else v) for k, v in vars(args).items()},
        "split_by": args.split_by,
        "counts": {kind: {split: len(loaded[kind][split]) for split in SPLITS} for kind in loaded},
        "seconds": {kind: {split: round(sum(len(a) for _, _, a in loaded[kind][split]) / rt.SAMPLE_RATE, 2) for split in SPLITS} for kind in loaded},
        "pcm": pcm_info,
        "mixes": mix_counts,
        "features": features,
        "sequence_seconds": SEQUENCE_SECONDS,
        "feature_layout": "per frame: 65 input features, 32 target band gains, 1 VAD label (float32)",
    }
    (out / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\ndataset ready: {out}")
    print(f"  manifest: {out / 'manifest.csv'}")
    print(f"  summary:  {out / 'dataset.json'}")


if __name__ == "__main__":
    main()
