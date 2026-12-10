#!/usr/bin/env python3
"""Denoise one file or a whole folder with the pretrained model or a trained checkpoint.

    # pretrained model, one file
    python3 scripts/infer.py --model pretrained --input audio_sample/a.wav --output outputs/pretrained

    # trained checkpoint, whole folder, with a CSV of DNSMOS scores
    python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth \\
        --input audio_sample --output outputs/best --metrics dnsmos

    # test set with clean references: reference metrics against the clean files
    python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth \\
        --input data/dataset/online_v1/test/mixes/noisy --clean-dir data/dataset/online_v1/test/mixes/clean \\
        --output outputs/test_best --metrics all

    # same, plus outputs/test_best/analysis/inference_report.html with the plots (see scripts/plot_inference.py)
    python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth \\
        --input data/dataset/online_v1/test/mixes/noisy --clean-dir data/dataset/online_v1/test/mixes/clean \\
        --output outputs/test_best --metrics all --plots
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_inference as pi  # noqa: E402
import rnnoise_metrics as rm  # noqa: E402
import rnnoise_tools as rt  # noqa: E402


def find_clean(clean_dir: Path, rel: Path) -> Path | None:
    for candidate in (clean_dir / rel, clean_dir / rel.name):
        if candidate.is_file():
            return candidate
    matches = [p for p in rt.list_audio(clean_dir) if p.stem == rel.stem]
    return matches[0] if len(matches) == 1 else None


def fmt(value) -> str:
    if isinstance(value, float):
        return "" if not math.isfinite(value) else f"{value:.4f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="'pretrained', a .pth checkpoint, or a folder with rnnoise_data.c/.h")
    parser.add_argument("--input", type=Path, required=True, help="audio file or folder (wav, flac, mp3, ...)")
    parser.add_argument("--output", type=Path, required=True, help="output folder (or .wav path when --input is one file)")
    parser.add_argument("--recursive", action="store_true", help="also process sub-folders of --input")
    parser.add_argument("--keep-input-rate", action="store_true", help="write each output at its input sample rate (default 48 kHz)")
    parser.add_argument("--clean-dir", type=Path, help="clean references with matching file names, for reference metrics")
    parser.add_argument("--metrics", default="none", help="none, all, or a list: pesq,stoi,si_sdr,fwsegsnr,dnsmos")
    parser.add_argument("--dnsmos-onnx", type=Path, default=rt.default_dnsmos_path())
    parser.add_argument("--csv", type=Path, help="results CSV (default <output>/inference.csv)")
    parser.add_argument("--rnnoise-dir", type=Path, default=rt.default_rnnoise_dir())
    parser.add_argument("--cache-dir", type=Path, default=rt.default_cache_dir())
    parser.add_argument("--plots", action="store_true", help="write <output>/analysis/inference_report.html with waveform, spectrogram, per-file and per-SNR plots")
    parser.add_argument("--plot-best", type=int, default=2, help="waveform and spectrogram plots for the N files that improved most (default 2)")
    parser.add_argument("--plot-worst", type=int, default=2, help="waveform and spectrogram plots for the N files that improved least or got worse (default 2)")
    parser.add_argument("--plot-seconds", type=float, default=10.0, help="seconds of each file shown in the waveform plots (default 10)")
    args = parser.parse_args()

    rt.require_ffmpeg()
    rnnoise_dir = rt.check_rnnoise_dir(args.rnnoise_dir)
    metrics = rm.parse_metric_list(args.metrics)
    if not args.input.exists():
        sys.exit(f"--input not found: {args.input}")
    if args.plots:
        pi.check_matplotlib()
        if args.plot_best < 0 or args.plot_worst < 0:
            sys.exit("--plot-best and --plot-worst must be 0 or more")
    if args.clean_dir is not None and not args.clean_dir.is_dir():
        sys.exit(f"--clean-dir not found: {args.clean_dir}")
    reference = [m for m in metrics if rm.METRICS[m].needs_reference]
    if reference and args.clean_dir is None:
        print(f"note: {reference} need --clean-dir; only no-reference metrics will be computed")
    dnsmos = rm.Dnsmos(args.dnsmos_onnx) if "dnsmos" in metrics else None

    binary, description = rt.resolve_model(args.model, rnnoise_dir, args.cache_dir)
    files = rt.list_audio(args.input, recursive=args.recursive)
    if not files:
        sys.exit(f"no audio files found in {args.input}")

    single = args.input.is_file()
    if single and args.output.suffix.lower() == ".wav":
        targets = [args.output]
        out_root = args.output.parent
    else:
        out_root = args.output
        base = args.input.parent if single else args.input
        targets = [out_root / f.relative_to(base).with_suffix(".wav") for f in files]
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.csv or out_root / "inference.csv"

    metric_cols = [c for m in metrics for c in rm.METRIC_COLUMNS[m]]
    columns = ["input", "output", "clean", "model", "input_rate", "duration_s", "process_s", "realtime_factor"]
    columns += metric_cols + [f"{c}_input" for c in metric_cols] + (["si_sdri"] if "si_sdr" in metrics else [])
    rows = []
    keeper = pi.SampleKeeper(args.plot_best, args.plot_worst)
    print(f"model: {description}")
    print(f"{len(files)} file(s) -> {out_root}")
    for index, (src, dst) in enumerate(zip(files, targets), start=1):
        input_rate = rt.probe_sample_rate(src)
        noisy = rt.load_audio(src)
        start = time.time()
        enhanced = rt.denoise_array(binary, noisy)
        elapsed = time.time() - start
        rt.write_wav(dst, enhanced, out_rate=input_rate if args.keep_input_rate else None)
        duration = len(noisy) / rt.SAMPLE_RATE
        row = {
            "input": str(src), "output": str(dst), "clean": "", "model": args.model, "input_rate": input_rate,
            "duration_s": round(duration, 3), "process_s": round(elapsed, 3),
            "realtime_factor": round(duration / elapsed, 1) if elapsed > 0 else "",
        }
        if metrics:
            clean = None
            if args.clean_dir is not None:
                rel = src.relative_to(args.input) if not single else Path(src.name)
                clean_path = find_clean(args.clean_dir, rel)
                if clean_path is None:
                    print(f"  no clean match for {src.name} in {args.clean_dir}")
                else:
                    row["clean"] = str(clean_path)
                    clean = rt.load_audio(clean_path)
            scores = rm.score(metrics, enhanced, rt.SAMPLE_RATE, clean, dnsmos)
            base = rm.score(metrics, noisy, rt.SAMPLE_RATE, clean, dnsmos)
            row.update(scores)
            row.update({f"{k}_input": v for k, v in base.items()})
            if "si_sdr" in scores and "si_sdr" in base:
                row["si_sdri"] = scores["si_sdr"] - base["si_sdr"]
        rows.append(row)
        if args.plots:
            keeper.add(src.stem, noisy, enhanced, row)
        shown = "  ".join(f"{c}={fmt(row[c])}" for c in metric_cols + ["si_sdri"] if c in row)
        print(f"[{index}/{len(files)}] {src.name} -> {dst}  {shown}".rstrip())

    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([fmt(row.get(c, "")) for c in columns])
    if metric_cols:
        means = rm.mean_scores(rows, metric_cols + [f"{c}_input" for c in metric_cols] + ["si_sdri"])
        print("\nmean over files (enhanced vs. input):")
        for column in metric_cols:
            print(f"  {column:12s} {fmt(means[column]):>8s}  input {fmt(means[column + '_input']):>8s}")
        if "si_sdr" in metrics:
            print(f"  {'si_sdri':12s} {fmt(means['si_sdri']):>8s}")
    print(f"results: {csv_path}")
    if args.plots:
        report = pi.generate_run(out_root / "analysis", rows, keeper, args.plot_seconds,
                                 info={"model": description, "input": str(args.input), "clean_dir": str(args.clean_dir) if args.clean_dir else ""})
        print(f"report: {report}")


if __name__ == "__main__":
    main()
