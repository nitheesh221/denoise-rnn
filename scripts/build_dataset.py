#!/usr/bin/env python3
"""Turn folders of clean speech and noise into an RNNoise training dataset.

Splits files (not audio segments) into train / val / test with a fixed seed,
so no recording appears in two splits. Then writes:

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


def group_key(path: Path, roots: list[Path], split_by: str) -> str:
    if split_by == "file":
        return str(path)
    for root in roots:
        try:
            rel = path.relative_to(root.resolve())
        except ValueError:
            continue
        return str(root.resolve() / rel.parts[0]) if len(rel.parts) > 1 else str(path)
    return str(path.parent)


def split_files(files: list[Path], roots: list[Path], split_by: str, val_ratio: float, test_ratio: float, seed: int) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for path in files:
        groups.setdefault(group_key(path, roots, split_by), []).append(path)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    n_train, n_val, _ = split_counts(len(order), val_ratio, test_ratio)
    parts = {"train": order[:n_train], "val": order[n_train : n_train + n_val], "test": order[n_train + n_val :]}
    return {split: sorted(p for key in keys for p in groups[key]) for split, keys in parts.items()}


def display_name(path: Path, roots: list[Path]) -> str:
    for root in roots:
        try:
            return "-".join(path.relative_to(root.resolve()).with_suffix("").parts)
        except ValueError:
            continue
    return path.stem


def spread(items: list, limit: int) -> list:
    """Up to `limit` items evenly spaced over the list (all when limit <= 0)."""
    if limit <= 0 or len(items) <= limit:
        return list(items)
    return [items[int(i * len(items) / limit)] for i in range(limit)]


class PcmWriter:
    """Appends audio to a raw 16-bit PCM file without holding it in memory."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.handle = path.open("wb")
        self.samples = 0

    def add(self, audio: np.ndarray) -> None:
        rt.to_int16(audio).tofile(self.handle)
        self.samples += len(audio)

    def close(self, min_seconds: float) -> tuple[float, float, bool]:
        self.handle.close()
        raw_seconds = self.samples / rt.SAMPLE_RATE
        need = int(min_seconds * rt.SAMPLE_RATE)
        if 0 < self.samples < need:
            signal = np.fromfile(self.path, dtype=np.int16)
            np.tile(signal, -(-need // len(signal)))[:need].tofile(self.path)
            return raw_seconds, need / rt.SAMPLE_RATE, True
        return raw_seconds, raw_seconds, False


def unique_name(name: str, used: set[str]) -> str:
    candidate = name
    index = 1
    while candidate in used:
        index += 1
        candidate = f"{name}_{index}"
    used.add(candidate)
    return candidate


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
    parser.add_argument("--train-sequences", type=int, default=1000, help="20 s training mixtures to dump (default 1000)")
    parser.add_argument("--val-sequences", type=int, default=100, help="20 s validation mixtures to dump (default 100, 0 to skip)")
    parser.add_argument("--mix-snrs", type=float, nargs="+", default=[0.0, 5.0, 10.0, 15.0], help="SNRs in dB for val/test mixes")
    parser.add_argument("--rir-list", type=Path, default=None, help="optional list of RIR files for reverberation")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="parallel dump_features processes")
    parser.add_argument("--split-by", choices=["file", "folder"], default="file",
                        help="file: split single files; folder: keep each first-level sub-folder in one split (default file)")
    parser.add_argument("--mix-files", type=int, default=0,
                        help="val/test pairs from at most N speech and N noise files per split, evenly spread (default 0 = all)")
    parser.add_argument("--no-split-copies", action="store_true",
                        help="do not write <split>/<kind>/*.wav copies (saves disk on large datasets)")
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

    roots = {"speech": args.speech_dir, "noise": args.noise_dir, "fg_noise": args.fg_noise_dir}
    sources = {
        "speech": split_files(gather(args.speech_dir, "speech"), args.speech_dir, args.split_by, args.val_ratio, args.test_ratio, args.seed),
        "noise": split_files(gather(args.noise_dir, "noise"), args.noise_dir, args.split_by, args.val_ratio, args.test_ratio, args.seed + 1),
    }
    if args.fg_noise_dir:
        fg_files = gather(args.fg_noise_dir, "foreground noise")
        sources["fg_noise"] = {"train": sorted(fg_files), "val": [], "test": []}

    pcm_dir = out / "pcm"
    pcm_info = {}
    manifest_rows = []
    stats: dict[str, dict[str, dict[str, float]]] = {}
    mix_items: dict[str, dict[str, list[tuple[str, Path, np.ndarray]]]] = {"speech": {}, "noise": {}}
    for kind, splits in sources.items():
        stats[kind] = {}
        for split in SPLITS:
            dest = out / split / kind
            if not args.no_split_copies:
                dest.mkdir(parents=True, exist_ok=True)
            for_mixes = set(spread(splits[split], args.mix_files)) if kind in mix_items and split in ("val", "test") else set()
            writer = PcmWriter(pcm_dir / f"{split}_{kind}.pcm") if split in ("train", "val") and splits[split] else None
            used: set[str] = set()
            items = []
            files = 0
            samples = 0
            for src in splits[split]:
                name = unique_name(display_name(src, roots[kind]), used)
                audio = rt.load_audio(src)
                if len(audio) < rt.FRAME_SIZE * 2:
                    print(f"skipping {src}: shorter than 20 ms")
                    continue
                if not args.no_split_copies:
                    rt.write_wav(dest / f"{name}.wav", audio)
                if writer is not None:
                    writer.add(audio)
                if src in for_mixes:
                    items.append((name, src, audio))
                files += 1
                samples += len(audio)
                manifest_rows.append({
                    "kind": kind, "split": split, "name": name,
                    "file": "" if args.no_split_copies else f"{split}/{kind}/{name}.wav", "source": str(src),
                    "duration_s": round(len(audio) / rt.SAMPLE_RATE, 3),
                })
            if writer is not None:
                raw, final, tiled = writer.close(MIN_PCM_SECONDS)
                pcm_info[f"{split}_{kind}"] = {"seconds": round(raw, 2), "pcm_seconds": round(final, 2), "tiled": tiled}
                if tiled:
                    print(f"note: {split} {kind} is {raw:.1f} s; repeated to {final:.1f} s because dump_features reads 20 s windows")
            if kind in mix_items:
                mix_items[kind][split] = items
            stats[kind][split] = {"files": files, "seconds": samples / rt.SAMPLE_RATE}
            if files:
                seconds = samples / rt.SAMPLE_RATE
                print(f"{split:5s} {kind:8s} {files:6d} files  {seconds:10.1f} s  ({seconds / 3600:.2f} h)")

    for kind in ("speech", "noise"):
        for split in ("train", "val") if args.val_ratio > 0 else ("train",):
            if not stats[kind][split]["files"]:
                sys.exit(f"the {split} split has no {kind} files. Add files or change the ratios.")

    with (out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["kind", "split", "name", "file", "source", "duration_s"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    for split in ("train", "val"):
        if not stats["speech"][split]["files"]:
            continue
        fg_path = pcm_dir / f"{split}_fg_noise.pcm"
        if not fg_path.is_file():
            shutil.copy2(pcm_dir / f"{split}_noise.pcm", fg_path)

    mix_counts = {}
    for offset, split in enumerate(("val", "test")):
        if mix_items["speech"][split] and mix_items["noise"][split]:
            mix_counts[split] = build_mixes(out / split, mix_items["speech"][split], mix_items["noise"][split], args.mix_snrs, args.seed + 10 + offset)
            print(f"{split}: {mix_counts[split]} clean/noisy pairs in {out / split / 'mixes'}")

    features = {}
    if not args.skip_features:
        feat_dir = out / "features"
        feat_dir.mkdir(exist_ok=True)
        plan = [("train", args.train_sequences)]
        if args.val_sequences > 0 and stats["speech"]["val"]["files"]:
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
        "counts": {kind: {split: int(stats[kind][split]["files"]) for split in SPLITS} for kind in stats},
        "seconds": {kind: {split: round(stats[kind][split]["seconds"], 2) for split in SPLITS} for kind in stats},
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
