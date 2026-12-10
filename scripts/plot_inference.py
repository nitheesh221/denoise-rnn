#!/usr/bin/env python3
"""HTML reports with plots for denoising results: one run (infer.py --plots), or two runs side by side.

    # per run, written by infer.py with --plots to <output>/analysis/inference_report.html
    python3 scripts/infer.py --model runs/online_v1_ft/checkpoints/best.pth \\
        --input data/dataset/online_v1/test/mixes/noisy --clean-dir data/dataset/online_v1/test/mixes/clean \\
        --output outputs/test_best --metrics pesq,stoi,si_sdr,fwsegsnr --plots

    # side by side, from two inference runs (folders or inference.csv files)
    python3 scripts/plot_inference.py --compare outputs/test_pretrained outputs/test_best \\
        --labels pretrained trained --out outputs/compare

Every plot is embedded in the HTML file; no .png files are written.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import html_report as hr  # noqa: E402

SAMPLE_RATE = 48000
NFFT = 512
DPI = 100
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


def metrics_in(rows: list[dict]) -> list[str]:
    keys = set().union(*(row.keys() for row in rows)) if rows else set()
    return [m for m in ORDER if m in keys and f"{m}_input" in keys]


def mean_of(values) -> float:
    kept = [float(v) for v in values if finite(v)]
    return float(np.mean(kept)) if kept else float("nan")


def num_text(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if finite(value) else "-"


RANK_METRICS = ["pesq", "si_sdr", "stoi", "fwsegsnr", "dnsmos_ovrl"]


class SampleKeeper:
    """Keeps the audio of the files worth plotting: the worst and best by score change, else the first ones.

    Only a handful of files are held in memory, however large the input folder is. Files are ranked by the
    change of one metric (denoised minus noisy input), chosen from the first file that has scores.
    """

    def __init__(self, best: int, worst: int) -> None:
        self.best_n, self.worst_n = best, worst
        self.metric: str | None = None
        self.ranked: list[tuple[float, str, np.ndarray, np.ndarray]] = []
        self.first: list[tuple[str, np.ndarray, np.ndarray]] = []

    def delta(self, row: dict) -> float | None:
        candidates = [self.metric] if self.metric else RANK_METRICS
        for metric in candidates:
            if finite(row.get(metric)) and finite(row.get(f"{metric}_input")):
                self.metric = metric
                return float(row[metric]) - float(row[f"{metric}_input"])
        return None

    def add(self, name: str, noisy: np.ndarray, enhanced: np.ndarray, row: dict) -> None:
        if len(self.first) < self.best_n + self.worst_n:
            self.first.append((name, noisy, enhanced))
        change = self.delta(row)
        if change is None:
            return
        self.ranked.append((change, name, noisy, enhanced))
        self.ranked.sort(key=lambda item: item[0])
        keep_low = self.ranked[: self.worst_n]
        keep_high = self.ranked[len(self.ranked) - self.best_n :] if self.best_n else []
        merged = {id(item): item for item in keep_low + keep_high}
        self.ranked = sorted(merged.values(), key=lambda item: item[0])

    def selection(self) -> tuple[list[tuple[str, np.ndarray, np.ndarray, str]], str]:
        """The files to plot with a label each, worst first, and a sentence that says how they were chosen."""
        if self.best_n + self.worst_n == 0:
            return [], "Waveform plots are off (--plot-best 0 --plot-worst 0)."
        if not self.ranked:
            files = [(name, noisy, enhanced, "first file") for name, noisy, enhanced in self.first]
            return files, (f"The first {len(files)} file(s), because there are no scores to rank by "
                           "(needs --clean-dir and --metrics, or the dnsmos metric).")
        label = LABELS.get(self.metric, self.metric)
        worst = self.ranked[: self.worst_n]
        worst_ids = {id(item) for item in worst}
        best = [item for item in self.ranked[len(self.ranked) - self.best_n :] if id(item) not in worst_ids] if self.best_n else []
        files = [(name, noisy, enhanced, f"worst #{i} ({label} {change:+.3f})") for i, (change, name, noisy, enhanced) in enumerate(worst, start=1)]
        files += [(name, noisy, enhanced, f"best #{i} ({label} {change:+.3f})")
                  for i, (change, name, noisy, enhanced) in enumerate(reversed(best), start=1)]
        return files, (f"The {len(worst)} worst and {len(best)} best file(s) by change in {label} (denoised minus noisy input), worst first. "
                       "Scores use the full file.")


def waveform_spectrogram(name: str, noisy: np.ndarray, enhanced: np.ndarray, seconds: float) -> str:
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
    fig.tight_layout()
    return hr.fig_to_uri(fig, DPI)


def per_file_metrics(rows: list[dict]) -> str | None:
    plt = pyplot()
    metrics = metrics_in(rows)
    usable = [r for r in rows if all(finite(r.get(m)) and finite(r.get(f"{m}_input")) for m in metrics)]
    if not metrics or not usable:
        return None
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
    fig.tight_layout()
    return hr.fig_to_uri(fig, DPI)


def by_snr(rows: list[dict]) -> str | None:
    plt = pyplot()
    metrics = metrics_in(rows)
    groups: dict[float, list[dict]] = {}
    for row in rows:
        snr = snr_of(Path(row["input"]).stem)
        if snr is not None:
            groups.setdefault(snr, []).append(row)
    if not metrics or not groups:
        return None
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
    fig.tight_layout()
    return hr.fig_to_uri(fig, DPI)


def summary_rows(rows: list[dict]) -> list[list[str]]:
    out = []
    for metric in metrics_in(rows):
        before = mean_of(r.get(f"{metric}_input") for r in rows)
        after = mean_of(r.get(metric) for r in rows)
        out.append([LABELS[metric], num_text(before), num_text(after), f"{after - before:+.3f}" if finite(before) and finite(after) else "-"])
    gain = mean_of(r.get("si_sdri") for r in rows)
    if finite(gain):
        out.append(["SI-SDRi (dB)", "-", num_text(gain), "-"])
    return out


def generate_run(out_dir: Path, rows: list[dict], keeper: SampleKeeper, seconds: float, info: dict | None = None) -> Path:
    info = info or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    rtf = mean_of(r.get("realtime_factor") for r in rows)
    facts = [("model", info.get("model")), ("input", info.get("input")), ("clean references", info.get("clean_dir") or "none"),
             ("files processed", len(rows)), ("mean speed", f"{rtf:.0f}x real time" if finite(rtf) else None)]
    sections = [hr.section("Run", hr.table(["item", "value"], [[k, v] for k, v in facts if v not in (None, "")]))]

    summary = summary_rows(rows)
    if summary:
        sections.append(hr.section(
            "Summary", hr.table(["metric", "noisy input", "denoised", "change"], summary),
            hr.paragraph(f"Mean over {len(rows)} file(s). Higher is better for every metric.", note=True)))
    else:
        sections.append(hr.section("Summary", hr.paragraph("No metrics were computed. Run infer.py with --metrics (and --clean-dir for the reference metrics) to get scores.", note=True)))

    sections.append(hr.section("How to read the plots", hr.bullet_list([
        "Waveform: the denoised output should follow the speech, and the removed part should look like noise. If the removed part has the shape of speech, the model is cutting speech.",
        "Spectrogram: noise shows as energy in the gaps between words. It should be lower in the denoised output while the speech bands stay.",
        "Per-file and per-SNR: the denoised bars should be higher than the noisy ones. Files where they are lower are the cases to listen to.",
    ])))

    samples, selection = keeper.selection()
    figures, skipped = [hr.paragraph(selection, note=True)], []
    for name, noisy, enhanced, label in samples:
        figures.append(hr.figure(
            f"{label}: {name}", waveform_spectrogram(name, noisy, enhanced, seconds),
            f"First {min(seconds, len(noisy) / SAMPLE_RATE):.1f} s of the file. Scores use the full file."))
    per_file = per_file_metrics(rows)
    if per_file:
        figures.append(hr.figure(
            "Per-file metrics, noisy input vs denoised", per_file,
            "One panel per metric, one pair of bars per file: red is the noisy input, green is the denoised output. "
            "Higher is better, so green above red means the model helped that file; green below red means it made it worse."))
    else:
        skipped.append("Per-file metrics need --clean-dir and --metrics.")
    per_snr = by_snr(rows)
    if per_snr:
        figures.append(hr.figure("Metrics by input SNR", per_snr, "SNR is how noisy the input was: low means very noisy, high means fairly clean. "
            "Each point is the average of the files at that level (n = number of files), the line is the spread across them. "
            "Higher is better; the green line should sit above the red one, usually by most at the lowest SNR."))
    else:
        skipped.append("Metrics by SNR need metric scores and file names that contain snr<dB>, as the test pairs from build_dataset.py do.")
    figures += [hr.paragraph(f"Plot skipped: {text}", note=True) for text in skipped]
    sections.append(hr.section("Plots", *figures))

    report = out_dir / "inference_report.html"
    report.write_text(hr.page("Inference report", "Denoised audio compared with the noisy input.", sections), encoding="utf-8")
    return report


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


def compare(sources: list[str], labels: list[str], out_dir: Path) -> Path:
    plt = pyplot()
    runs = [read_rows(source) for source in sources]
    metrics = [m for m in ORDER if all(any(finite(r.get(m)) for r in rows) for rows in runs)]
    if not metrics:
        sys.exit("the runs have no metrics in common to compare")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ["noisy input"] + labels
    table_rows, fig_values = [], {}
    for metric in metrics:
        values = [mean_of(r.get(f"{metric}_input") for r in runs[0])] + [mean_of(r.get(metric) for r in rows) for rows in runs]
        fig_values[metric] = values
        table_rows.append([LABELS[metric]] + [num_text(v) for v in values])

    fig, axes = plt.subplots(len(metrics), 1, figsize=(8, 2.4 * len(metrics)), squeeze=False)
    colors = [NOISY_COLOR] + [f"C{i}" for i in range(len(runs))]
    for ax, metric in zip(axes[:, 0], metrics):
        values = fig_values[metric]
        bars = ax.bar(np.arange(len(values)), values, color=colors, alpha=0.85)
        for bar, value in zip(bars, values):
            if finite(value):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(LABELS[metric], fontsize=9)
        ax.set_xticks(np.arange(len(values)))
        ax.set_xticklabels(names, fontsize=8)
    fig.tight_layout()
    uri = hr.fig_to_uri(fig, DPI)

    sections = [
        hr.section("Runs", hr.table(["label", "source", "files"], [[label, source, len(rows)] for label, source, rows in zip(labels, sources, runs)])),
        hr.section("Mean metrics", hr.table(["metric"] + names, table_rows),
                   hr.paragraph("Mean over files. Higher is better for every metric. Run both models on the same test pairs, or the numbers are not comparable.", note=True)),
        hr.section("Plot", hr.figure("Mean of each metric: noisy input vs each run", uri)),
    ]
    report = out_dir / "compare_report.html"
    report.write_text(hr.page("Inference comparison", " vs ".join(labels), sections), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", nargs="+", metavar="RUN", help="one or more inference folders or inference.csv files")
    parser.add_argument("--labels", nargs="+", help="names for the runs in --compare (default: folder names)")
    parser.add_argument("--out", type=Path, required=True, help="folder for compare_report.html")
    args = parser.parse_args()
    if not args.compare:
        parser.error("--compare needs at least one run; infer.py --plots writes the per-run report")
    check_matplotlib()
    labels = args.labels or [Path(s).name if Path(s).is_dir() else Path(s).parent.name for s in args.compare]
    if len(labels) != len(args.compare):
        parser.error("--labels needs one name per --compare run")
    print(f"report: {compare(args.compare, labels, args.out)}")


if __name__ == "__main__":
    main()
