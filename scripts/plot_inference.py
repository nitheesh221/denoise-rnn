#!/usr/bin/env python3
"""Plots for denoising results: per-run plots written by infer.py --plots, and a pretrained vs trained comparison.

    # per run, written by infer.py with --plots to <output>/analysis/
    python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth \\
        --input data/dataset/online_v1/test/mixes/noisy --clean-dir data/dataset/online_v1/test/mixes/clean \\
        --output outputs/test_best --metrics pesq,stoi,si_sdr,fwsegsnr --plots

    # side by side, from two inference runs (folders or inference.csv files)
    python3 scripts/plot_inference.py --compare outputs/test_pretrained outputs/test_best \\
        --labels pretrained trained --out outputs/compare
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48000
NFFT = 512
DPI = 130
SNR_PATTERN = re.compile(r"snr(-?\d+(?:\.\d+)?)")
ORDER = ["pesq", "stoi", "si_sdr", "fwsegsnr", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]
LABELS = {
    "pesq": "PESQ", "stoi": "STOI", "si_sdr": "SI-SDR (dB)", "fwsegsnr": "fwSegSNR (dB)",
    "dnsmos_sig": "DNSMOS SIG", "dnsmos_bak": "DNSMOS BAK", "dnsmos_ovrl": "DNSMOS OVRL",
}
NOISY_COLOR, DENOISED_COLOR = "tab:red", "tab:green"


def check_matplotlib() -> None:
    try:
        import matplotlib  # noqa: F401
    except ImportError as error:
        sys.exit(f"--plots needs matplotlib ({error}). Install with: python3 -m pip install matplotlib==3.9.4")


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def snr_of(name: str) -> float | None:
    match = SNR_PATTERN.search(name)
    return float(match.group(1)) if match else None


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def metrics_in(rows: list[dict]) -> list[str]:
    keys = set().union(*(row.keys() for row in rows)) if rows else set()
    return [m for m in ORDER if m in keys and f"{m}_input" in keys]


def waveform_spectrogram(path: Path, name: str, noisy: np.ndarray, enhanced: np.ndarray, seconds: float) -> None:
    plt = pyplot()
    limit = min(len(noisy), len(enhanced), int(seconds * SAMPLE_RATE))
    noisy, enhanced = noisy[:limit], enhanced[:limit]
    removed = noisy - enhanced
    t = np.arange(limit) / SAMPLE_RATE
    has_spectrogram = limit >= NFFT
    rows = 5 if has_spectrogram else 3
    fig, axes = plt.subplots(rows, 1, figsize=(11, 2.1 * rows), sharex=True)
    top = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(enhanced))), 1e-6)
    panels = ((axes[0], noisy, "noisy input"), (axes[1], enhanced, "denoised output"), (axes[2], removed, "removed (noisy minus denoised)"))
    for ax, signal, title in panels:
        ax.plot(t, signal, linewidth=0.4)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("amplitude", fontsize=8)
    for ax in axes[:2]:
        ax.set_ylim(-top, top)
    if has_spectrogram:
        for ax, signal, title in ((axes[3], noisy, "noisy input"), (axes[4], enhanced, "denoised output")):
            ax.specgram(signal, NFFT=NFFT, Fs=SAMPLE_RATE, noverlap=NFFT // 2, cmap="magma")
            ax.set_title(f"{title}, spectrogram", fontsize=9)
            ax.set_ylabel("Hz", fontsize=8)
            ax.set_ylim(0, SAMPLE_RATE / 2)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"{name}  (first {limit / SAMPLE_RATE:.1f} s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def per_file_metrics(path: Path, rows: list[dict]) -> bool:
    plt = pyplot()
    metrics = metrics_in(rows)
    usable = [r for r in rows if all(finite(r.get(m)) and finite(r.get(f"{m}_input")) for m in metrics)]
    if not metrics or not usable:
        return False
    x = np.arange(len(usable))
    names = [Path(r["input"]).stem for r in usable]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(8.0, 0.32 * len(usable) + 3), 2.6 * len(metrics)), squeeze=False)
    for ax, metric in zip(axes[:, 0], metrics):
        noisy = [float(r[f"{metric}_input"]) for r in usable]
        denoised = [float(r[metric]) for r in usable]
        ax.bar(x - 0.2, noisy, 0.4, color=NOISY_COLOR, alpha=0.7, label="noisy input")
        ax.bar(x + 0.2, denoised, 0.4, color=DENOISED_COLOR, label="denoised")
        ax.set_ylabel(LABELS[metric], fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=90, fontsize=6)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle("Per file: noisy input vs denoised", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return True


def by_snr(path: Path, rows: list[dict]) -> bool:
    plt = pyplot()
    metrics = metrics_in(rows)
    groups: dict[float, list[dict]] = {}
    for row in rows:
        snr = snr_of(Path(row["input"]).stem)
        if snr is not None:
            groups.setdefault(snr, []).append(row)
    if not metrics or not groups:
        return False
    snrs = sorted(groups)
    fig, axes = plt.subplots(len(metrics), 1, figsize=(8, 2.6 * len(metrics)), squeeze=False)
    for ax, metric in zip(axes[:, 0], metrics):
        for key, label, color, offset in (("_input", "noisy input", NOISY_COLOR, -0.1), ("", "denoised", DENOISED_COLOR, 0.1)):
            means, spreads = [], []
            for snr in snrs:
                values = [float(r[f"{metric}{key}"]) for r in groups[snr] if finite(r.get(f"{metric}{key}"))]
                means.append(float(np.mean(values)) if values else float("nan"))
                spreads.append(float(np.std(values)) if values else 0.0)
            ax.errorbar(np.arange(len(snrs)) + offset, means, yerr=spreads, fmt="o-", color=color, label=label, capsize=3)
        ax.set_ylabel(LABELS[metric], fontsize=9)
        ax.set_xticks(np.arange(len(snrs)))
        ax.set_xticklabels([f"{snr:g} dB\n(n={len(groups[snr])})" for snr in snrs], fontsize=8)
    axes[0, 0].legend(fontsize=8)
    axes[-1, 0].set_xlabel("input SNR (from file name)")
    fig.suptitle("Metrics by input SNR (mean, error bar = std)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return True


def read_rows(source: str) -> list[dict]:
    path = Path(source)
    if path.is_dir():
        path = path / "inference.csv"
    if not path.is_file():
        sys.exit(f"inference results not found: {path}")
    rows = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            parsed = {}
            for key, value in row.items():
                try:
                    parsed[key] = float(value) if value != "" else float("nan")
                except ValueError:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def compare(sources: list[str], labels: list[str], path: Path) -> bool:
    plt = pyplot()
    runs = [read_rows(source) for source in sources]
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = [m for m in ORDER if all(any(finite(r.get(m)) for r in rows) for rows in runs)]
    if not metrics:
        sys.exit("the runs have no metrics in common to compare")
    names = ["noisy input"] + labels
    fig, axes = plt.subplots(len(metrics), 1, figsize=(8, 2.4 * len(metrics)), squeeze=False)
    for ax, metric in zip(axes[:, 0], metrics):
        values = []
        first = [float(r[f"{metric}_input"]) for r in runs[0] if finite(r.get(f"{metric}_input"))]
        values.append(float(np.mean(first)) if first else float("nan"))
        for rows in runs:
            vals = [float(r[metric]) for r in rows if finite(r.get(metric))]
            values.append(float(np.mean(vals)) if vals else float("nan"))
        colors = [NOISY_COLOR] + [f"C{i}" for i in range(len(runs))]
        bars = ax.bar(np.arange(len(values)), values, color=colors, alpha=0.85)
        for bar, value in zip(bars, values):
            if finite(value):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(LABELS[metric], fontsize=9)
        ax.set_xticks(np.arange(len(values)))
        ax.set_xticklabels(names, fontsize=8)
    fig.suptitle("Mean over files: noisy input vs each run", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return True


def generate_run(out_dir: Path, rows: list[dict], samples: list[tuple[str, np.ndarray, np.ndarray]], seconds: float) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for index, (name, noisy, enhanced) in enumerate(samples, start=1):
        path = out_dir / f"waveform_{index:02d}_{safe_name(name)}.png"
        waveform_spectrogram(path, name, noisy, enhanced, seconds)
        written.append(path)
    per_file = out_dir / "per_file_metrics.png"
    if per_file_metrics(per_file, rows):
        written.append(per_file)
    per_snr = out_dir / "metrics_by_snr.png"
    if by_snr(per_snr, rows):
        written.append(per_snr)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", nargs="+", metavar="RUN", help="two or more inference folders or inference.csv files")
    parser.add_argument("--labels", nargs="+", help="names for the runs in --compare (default: folder names)")
    parser.add_argument("--out", type=Path, required=True, help="folder for the comparison plot")
    args = parser.parse_args()
    if not args.compare:
        parser.error("--compare needs at least one run; infer.py --plots writes the per-run plots")
    check_matplotlib()
    labels = args.labels or [Path(source).name or Path(source).parent.name for source in args.compare]
    if len(labels) != len(args.compare):
        parser.error("--labels needs one name per --compare run")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "compare_metrics.png"
    compare(args.compare, labels, path)
    print(f"comparison: {path}")


if __name__ == "__main__":
    main()
