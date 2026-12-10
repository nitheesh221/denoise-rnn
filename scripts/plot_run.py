#!/usr/bin/env python3
"""Plots and a short report for analysing a training run (root-cause analysis).

    python3 scripts/plot_run.py runs/online_v1_ft

Reads <run>/train_log.csv, top_n.csv, val_metrics_per_file.csv and config.json, and writes one file,
<run>/analysis/train_report.html, with every plot embedded (no .png files). It only reads the run folder,
so it is safe to run while training is still going. train.py calls it automatically at the end
(disable with --no-plots).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import html_report as hr  # noqa: E402

LOWER_IS_BETTER = {"train_loss", "val_loss"}
METRIC_ORDER = ["pesq", "stoi", "si_sdr", "fwsegsnr", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]
METRIC_LABELS = {
    "pesq": "PESQ", "stoi": "STOI", "si_sdr": "SI-SDR (dB)", "fwsegsnr": "fwSegSNR (dB)", "si_sdri": "SI-SDRi (dB)",
    "dnsmos_sig": "DNSMOS SIG", "dnsmos_bak": "DNSMOS BAK", "dnsmos_ovrl": "DNSMOS OVRL",
    "train_loss": "train loss", "val_loss": "validation loss",
}
BASELINE_COLOR, BEST_COLOR, NOISY_COLOR, TRAIN_COLOR, VAL_COLOR = "tab:gray", "tab:green", "tab:red", "tab:blue", "tab:orange"
DPI = 110


def num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def finite(value: float) -> bool:
    return math.isfinite(value)


def mean_or_nan(values) -> float:
    kept = [v for v in values if finite(v)]
    return float(np.mean(kept)) if kept else float("nan")


class Run:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        config_path = folder / "config.json"
        self.config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        by_epoch: dict[int, dict] = {}
        for row in read_csv(folder / "train_log.csv"):
            epoch = num(row.get("epoch"))
            if finite(epoch):
                by_epoch[int(epoch)] = row
        if not by_epoch:
            raise ValueError(f"{folder / 'train_log.csv'} has no epochs yet")
        self.rows = dict(sorted(by_epoch.items()))
        self.header = set(next(iter(self.rows.values())).keys())
        self.top = read_csv(folder / "top_n.csv")
        self.files_by_epoch: dict[int, dict[str, dict]] = {}
        for row in read_csv(folder / "val_metrics_per_file.csv"):
            epoch = num(row.get("epoch"))
            if finite(epoch):
                self.files_by_epoch.setdefault(int(epoch), {})[row["id"]] = row
        self.metrics = [m for m in METRIC_ORDER if f"{m}_noisy" in self.header and len(self.series(m)[0]) > 0]
        self.has_sdri = len(self.series("si_sdri")[0]) > 0
        last_row = list(self.rows.values())[-1]
        self.select = self.config.get("select_metric") or last_row.get("select_metric") or "val_loss"
        self.lower = self.select in LOWER_IS_BETTER
        self.last_epoch = max(self.rows)
        self.best_epoch = self._best_epoch()

    def series(self, name: str, min_epoch: int = 0) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for epoch, row in self.rows.items():
            value = num(row.get(name))
            if epoch >= min_epoch and finite(value):
                xs.append(epoch)
                ys.append(value)
        return np.array(xs, dtype=int), np.array(ys, dtype=float)

    def noisy_level(self, metric: str) -> float:
        _, values = self.series(f"{metric}_noisy")
        return float(values[0]) if len(values) else float("nan")

    def _best_epoch(self) -> int | None:
        for row in self.top:
            if row.get("rank") == "1" and finite(num(row.get("epoch"))):
                return int(num(row["epoch"]))
        epochs, scores = self.series("score")
        if len(scores) == 0:
            return None
        return int(epochs[np.argmin(scores) if self.lower else np.argmax(scores)])

    def score_of(self, epoch: int | None) -> float:
        return num(self.rows[epoch].get("score")) if epoch in self.rows else float("nan")

    def primary_metric(self) -> str | None:
        if self.select in self.metrics:
            return self.select
        if self.select == "si_sdri" and "si_sdr" in self.metrics:
            return "si_sdr"
        for candidate in ("pesq", "stoi", "si_sdr", "fwsegsnr"):
            if candidate in self.metrics:
                return candidate
        return self.metrics[0] if self.metrics else None

    def compare_epoch(self) -> int | None:
        """The epoch to compare with the baseline in per-file views: the best one, or the last one if the baseline is best."""
        if not self.files_by_epoch:
            return None
        if self.best_epoch is not None and self.best_epoch != 0 and self.best_epoch in self.files_by_epoch:
            return self.best_epoch
        return max(self.files_by_epoch)


def mark_epochs(ax, run: Run) -> None:
    if run.best_epoch is not None and run.best_epoch in run.rows:
        ax.axvline(run.best_epoch, color=BEST_COLOR, linestyle=":", linewidth=1.4, label=f"best checkpoint (epoch {run.best_epoch})")


def style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


# ------------------------------------------------------------------ plots


def plot_loss(run: Run) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    tx, ty = run.series("train_loss", min_epoch=1)
    vx, vy = run.series("val_loss")
    if len(tx):
        ax.plot(tx, ty, marker="o", markersize=3, color=TRAIN_COLOR, label="train loss")
    if len(vx):
        ax.plot(vx[vx >= 1], vy[vx >= 1], marker="o", markersize=3, color=VAL_COLOR, label="validation loss")
        if 0 in run.rows and finite(num(run.rows[0].get("val_loss"))):
            ax.axhline(num(run.rows[0]["val_loss"]), color=BASELINE_COLOR, linestyle="--", label="epoch 0 (--init model) val loss")
        low = int(vx[np.argmin(vy)])
        ax.scatter([low], [vy.min()], marker="*", s=140, color=VAL_COLOR, edgecolor="black", zorder=5, label=f"lowest val loss (epoch {low})")
        if len(tx) and len(vx[vx >= 1]):
            common = sorted(set(tx.tolist()) & set(vx.tolist()))
            if common:
                t_common = np.array([ty[list(tx).index(e)] for e in common])
                v_common = np.array([vy[list(vx).index(e)] for e in common])
                ax.fill_between(common, t_common, v_common, color=VAL_COLOR, alpha=0.12, label="generalisation gap")
    mark_epochs(ax, run)
    style(ax, "Loss: train vs validation", "loss")
    ax.legend(fontsize=8)

    ax = axes[1]
    for name, color, text in [("train_gain_loss", TRAIN_COLOR, "train gain"), ("val_gain_loss", VAL_COLOR, "val gain")]:
        xs, ys = run.series(name, min_epoch=0 if name.startswith("val") else 1)
        if len(xs):
            ax.plot(xs, ys, marker="o", markersize=3, color=color, label=text)
    ax2 = ax.twinx()
    for name, color, text in [("train_vad_loss", TRAIN_COLOR, "train vad"), ("val_vad_loss", VAL_COLOR, "val vad")]:
        xs, ys = run.series(name, min_epoch=0 if name.startswith("val") else 1)
        if len(xs):
            ax2.plot(xs, ys, marker="s", markersize=3, linestyle="--", color=color, label=text)
    ax2.set_ylabel("vad loss (dashed)")
    style(ax, "Loss components (gain: solid, vad: dashed)", "gain loss")
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=8)
    fig.tight_layout()
    return hr.fig_to_uri(fig, DPI)


def plot_metrics(run: Run) -> str:
    names = run.metrics + (["si_sdri"] if run.has_sdri else [])
    columns = min(3, len(names))
    rows = math.ceil(len(names) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 3.9 * rows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        xs, ys = run.series(name)
        ax.plot(xs, ys, marker="o", markersize=3, color=TRAIN_COLOR, label="model")
        noisy = run.noisy_level(name) if name != "si_sdri" else float("nan")
        if finite(noisy):
            ax.axhline(noisy, color=NOISY_COLOR, linestyle="--", label="noisy input")
        if 0 in xs:
            ax.axhline(ys[list(xs).index(0)], color=BASELINE_COLOR, linestyle="--", label="epoch 0 (--init model)")
        mark_epochs(ax, run)
        style(ax, METRIC_LABELS.get(name, name), METRIC_LABELS.get(name, name))
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.suptitle("Validation metrics per epoch (higher is better)", fontsize=12)
    fig.tight_layout()
    return hr.fig_to_uri(fig, DPI)


def plot_lr_time(run: Run) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    xs, ys = run.series("lr", min_epoch=1)
    axes[0].plot(xs, ys, marker="o", markersize=3, color=TRAIN_COLOR)
    style(axes[0], "Learning rate at the end of each epoch", "learning rate")
    ex, ey = run.series("epoch_seconds", min_epoch=1)
    vx, vy = run.series("val_seconds", min_epoch=1)
    axes[1].bar(ex, ey, color=TRAIN_COLOR, label="training")
    if len(vx):
        axes[1].bar(vx, vy, bottom=[ey[list(ex).index(e)] if e in ex else 0 for e in vx], color=VAL_COLOR, label="validation")
    style(axes[1], "Seconds per epoch", "seconds")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return hr.fig_to_uri(fig, DPI)


def snr_of(row: dict) -> float:
    return num(row.get("snr_db"))


def plot_by_snr(run: Run) -> str | None:
    if not run.files_by_epoch or not run.metrics:
        return None
    compare = run.compare_epoch()
    columns_epochs = []
    if 0 in run.files_by_epoch:
        columns_epochs.append((0, "epoch 0 (--init model)", BASELINE_COLOR))
    if compare is not None and compare != 0:
        label = f"best (epoch {compare})" if compare == run.best_epoch else f"last (epoch {compare})"
        columns_epochs.append((compare, label, BEST_COLOR))
    last = max(run.files_by_epoch)
    if last not in (0, compare):
        columns_epochs.append((last, f"last (epoch {last})", TRAIN_COLOR))
    reference = run.files_by_epoch[compare if compare is not None else last]
    snrs = sorted({snr_of(r) for r in reference.values() if finite(snr_of(r))})
    if not snrs:
        return None
    names = run.metrics[:4]
    columns = min(2, len(names))
    rows = math.ceil(len(names) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(6.4 * columns, 4 * rows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        groups = [("noisy input", NOISY_COLOR, [mean_or_nan(num(r.get(f"{name}_noisy")) for r in reference.values() if snr_of(r) == s) for s in snrs])]
        for epoch, label, color in columns_epochs:
            rows_for_epoch = run.files_by_epoch[epoch].values()
            groups.append((label, color, [mean_or_nan(num(r.get(name)) for r in rows_for_epoch if snr_of(r) == s) for s in snrs]))
        width = 0.8 / len(groups)
        for index, (label, color, values) in enumerate(groups):
            ax.bar(np.arange(len(snrs)) + index * width, values, width, label=label, color=color)
        ax.set_xticks(np.arange(len(snrs)) + 0.4 - width / 2)
        ax.set_xticklabels([f"{s:g} dB" for s in snrs])
        ax.set_title(METRIC_LABELS.get(name, name) + " by input SNR", fontsize=11)
        ax.set_xlabel("input SNR of the validation pair")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    return hr.fig_to_uri(fig, DPI)


def file_deltas(run: Run, metric: str) -> tuple[list[tuple[str, float, float]], str]:
    compare = run.compare_epoch()
    if compare is None:
        return [], ""
    current = run.files_by_epoch[compare]
    base_epoch = 0 if 0 in run.files_by_epoch and compare != 0 else None
    reference = "epoch 0 (--init model)" if base_epoch is not None else "the noisy input"
    out = []
    for fid, row in current.items():
        now = num(row.get(metric))
        before = num(run.files_by_epoch[0].get(fid, {}).get(metric)) if base_epoch is not None else num(row.get(f"{metric}_noisy"))
        if finite(now) and finite(before):
            out.append((fid, snr_of(row), now - before))
    label = f"epoch {compare}" + (" (best)" if compare == run.best_epoch else " (last)")
    return out, f"{label} vs {reference}"


def plot_per_file(run: Run) -> str | None:
    metric = run.primary_metric()
    if metric is None:
        return None
    deltas, description = file_deltas(run, metric)
    if not deltas:
        return None
    deltas.sort(key=lambda item: item[2])
    shown = deltas if len(deltas) <= 40 else deltas[:20] + deltas[-20:]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.28 * len(shown) + 1.5)))
    ax.barh(range(len(shown)), [d[2] for d in shown], color=[BEST_COLOR if d[2] >= 0 else NOISY_COLOR for d in shown])
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([d[0] for d in shown], fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"change in {METRIC_LABELS.get(metric, metric)}")
    ax.set_title(f"Per-file change, {description}" + ("  (20 worst and 20 best of %d)" % len(deltas) if len(deltas) > 40 else ""), fontsize=10)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return hr.fig_to_uri(fig, DPI)


# ------------------------------------------------------------------ diagnosis


def oriented_gain(lower: bool, new: float, old: float) -> float:
    return (old - new) if lower else (new - old)


def relative(delta: float, reference: float) -> str:
    return f"{100 * delta / abs(reference):+.1f}%" if finite(reference) and reference != 0 else "n/a"


def diagnose(run: Run) -> list[tuple[str, str]]:
    findings: list[tuple[str, str]] = []
    name = METRIC_LABELS.get(run.select, run.select)

    epochs, scores = run.series("score")
    baseline = run.score_of(0) if 0 in run.rows else float("nan")
    best = run.score_of(run.best_epoch)
    if run.best_epoch is not None and finite(best):
        if run.best_epoch == 0:
            findings.append(("warn", f"No trained epoch beat the --init model on {name} (best is epoch 0, {best:.4f}). "
                                     "Fine-tuning did not help on this validation set; more or better-matched data is the lever, not more epochs."))
        elif finite(baseline):
            gain = oriented_gain(run.lower, best, baseline)
            findings.append(("ok" if gain > 0 else "warn",
                             f"Best epoch {run.best_epoch}: {name} {best:.4f} vs {baseline:.4f} for the --init model "
                             f"({relative(gain, baseline)} {'better' if gain > 0 else 'worse'})."))
        else:
            findings.append(("info", f"Best epoch {run.best_epoch}: {name} {best:.4f}. No epoch-0 baseline was logged (--no-baseline or resumed run)."))

    trained = [(e, s) for e, s in zip(epochs, scores) if e >= 1]
    if len(trained) >= 6:
        window = max(3, math.ceil(0.2 * len(trained)))
        before = [s for _, s in trained[:-window]]
        after = [s for _, s in trained[-window:]]
        top_before = min(before) if run.lower else max(before)
        top_after = min(after) if run.lower else max(after)
        gain = oriented_gain(run.lower, top_after, top_before)
        threshold = 0.005 * abs(top_before) if top_before else 0.0
        if gain > threshold:
            findings.append(("info", f"Still improving: the last {window} validated epochs beat all earlier ones on {name} "
                                     f"({relative(gain, top_before)}). Train longer (--epochs) and use --resume to continue."))
        else:
            findings.append(("ok", f"Plateau: the last {window} validated epochs added no real gain on {name} "
                                   f"(best so far is epoch {run.best_epoch}). More epochs on this data will not help."))
    elif trained:
        findings.append(("info", f"Only {len(trained)} validated epoch(s): too few to judge convergence."))

    tx, ty = run.series("train_loss", min_epoch=1)
    vx, vy = run.series("val_loss", min_epoch=1)
    if len(vx) >= 3 and len(tx):
        low_epoch = int(vx[np.argmin(vy)])
        low = float(vy.min())
        final_val = float(vy[-1])
        train_at_low = ty[list(tx).index(low_epoch)] if low_epoch in tx else float("nan")
        rose = (final_val - low) / low if low > 0 else 0.0
        if rose > 0.05 and low_epoch < vx[-1] - 1 and finite(train_at_low) and ty[-1] < train_at_low:
            findings.append(("warn", f"Overfitting: validation loss is lowest at epoch {low_epoch} ({low:.4f}) and rose {100 * rose:.0f}% by epoch {int(vx[-1])} "
                                     f"while train loss kept falling ({train_at_low:.4f} to {ty[-1]:.4f}). Keep the best checkpoint; add data variety, not epochs."))
        ratio = final_val / ty[-1] if ty[-1] > 0 else float("nan")
        if finite(ratio) and ratio > 1.3:
            findings.append(("warn", f"Generalisation gap: final validation loss is {ratio:.2f}x the train loss ({final_val:.4f} vs {ty[-1]:.4f}). "
                                     "The model fits the training mixes better than unseen ones."))
        elif finite(ratio):
            findings.append(("ok", f"Train and validation loss are close at the end ({ratio:.2f}x)."))
        if run.best_epoch is not None and run.select != "val_loss" and low_epoch != run.best_epoch and run.best_epoch > 0:
            findings.append(("info", f"The best {name} epoch ({run.best_epoch}) differs from the lowest-val-loss epoch ({low_epoch}). "
                                     "That is normal; compare both checkpoints on the test set with infer.py."))

    blank = [e for e, r in run.rows.items() if e >= 1 and not finite(num(r.get("train_loss")))]
    if blank:
        findings.append(("warn", f"Train loss is blank (NaN/inf is logged as blank) at epoch(s) {', '.join(map(str, blank[:5]))}: training diverged. "
                                 "Lower --lr or check the features."))
    elif len(ty) >= 2:
        spikes = [int(tx[i]) for i in range(1, len(ty)) if ty[i] > 1.5 * ty[i - 1]]
        if spikes:
            findings.append(("warn", f"Train loss jumped by more than 50% at epoch(s) {', '.join(map(str, spikes))}: unstable training. Lower --lr."))

    metric = run.primary_metric()
    if metric is not None and run.best_epoch is not None and run.best_epoch in run.rows:
        noisy = run.noisy_level(metric)
        now = num(run.rows[run.best_epoch].get(metric))
        if finite(noisy) and finite(now):
            if now < noisy:
                findings.append(("warn", f"At the best epoch {METRIC_LABELS.get(metric, metric)} is {now:.3f}, below the noisy input ({noisy:.3f}): the denoised audio scores worse than doing nothing."))
            else:
                findings.append(("ok", f"At the best epoch {METRIC_LABELS.get(metric, metric)} is {now:.3f} against {noisy:.3f} for the noisy input."))
        deltas, description = file_deltas(run, metric)
        if deltas:
            worse = [d for d in deltas if d[2] < 0]
            findings.append(("info" if len(worse) <= len(deltas) // 3 else "warn",
                             f"{METRIC_LABELS.get(metric, metric)} per file, {description}: improved on {len(deltas) - len(worse)} of {len(deltas)} files."))
            if worse:
                worst = sorted(deltas, key=lambda item: item[2])[:3]
                findings.append(("info", "Largest drops: " + "; ".join(f"{fid} ({delta:+.3f})" for fid, _, delta in worst) + "."))
            by_snr: dict[float, list[float]] = {}
            for _, snr, delta in deltas:
                if finite(snr):
                    by_snr.setdefault(snr, []).append(delta)
            negative = [f"{snr:g} dB ({np.mean(v):+.3f})" for snr, v in sorted(by_snr.items()) if np.mean(v) < 0]
            if negative:
                findings.append(("warn", f"Mean change is negative at input SNR {', '.join(negative)}: the model got worse for those conditions."))

    summary = run.config.get("dataset_summary") or (run.config.get("plan") or {}).get("dataset_summary")
    if isinstance(summary, dict):
        try:
            speech, noise = summary["speech"]["train"], summary["noise"]["train"]
            if speech < 50 or noise < 20:
                findings.append(("warn", f"Small training set: {speech} speech file(s) and {noise} noise file(s). Sequences are random remixes of these files, "
                                         "so gains on held-out data stay small and may not carry over to real recordings. Add more speakers and noise types."))
        except (KeyError, TypeError):
            pass
    return findings


# ------------------------------------------------------------------ report


def fmt(value) -> str:
    value = num(value) if not isinstance(value, float) else value
    return f"{value:.4f}" if finite(value) else "-"


CAPTIONS = {
    "Loss: train vs validation": (
        "Left: loss on the training data (blue) and on the held-out validation data (orange). Lower is better. "
        "The star is the epoch with the lowest validation loss, and the shaded band is the gap between the two lines. "
        "Healthy: both fall together. If blue keeps falling while orange flattens or rises, the model is starting to memorise the training data. "
        "Right: the same loss split into its two parts, gain (how well the noise is removed, solid) and VAD (speech or not, dashed)."),
    "Validation metrics per epoch": (
        "Quality scores on the validation files after each epoch. Higher is better. "
        "Red dashed line: the noisy input, so the blue line should end well above it. "
        "Gray dashed line: the starting model (epoch 0); the blue line should end above it too. "
        "Green dotted line: the epoch of the best checkpoint. A flat blue line means more epochs are not helping."),
    "Learning rate and time per epoch": (
        "Left: the learning rate, the size of each training step, at the end of every epoch. "
        "It should follow the schedule you chose, usually falling over time. "
        "Right: seconds each epoch took, training (blue) plus validation (orange). Sudden jumps point to a slow disk or a busy machine."),
    "Metrics by input SNR": (
        "SNR is how noisy the input was: low means very noisy, high means fairly clean. "
        "Each group of bars is the average score of the validation files at that noise level. Higher is better. "
        "Red is the noisy input, gray the starting model (epoch 0), green the best epoch, blue the last epoch. "
        "Training worked if the green bars are above red and gray at every level. If it only helps on clean input, the model is weak on the noisy cases that matter most."),
    "Per-file change": (
        "How much each validation file changed, in the main score. Green bars improved, red bars got worse, and zero means no change. "
        "Files are sorted with the worst at the top, and it compares the best epoch with the starting model (epoch 0), or with the noisy input if there is no epoch 0. "
        "Mostly green is good. A few red bars show which files to listen to first."),
}


def report_html(run: Run, plots: list[tuple[str, str]], failures: list[str]) -> str:
    config, env = run.config, run.config.get("environment", {})
    plan = config.get("plan") or {}
    subtitle = f"Run folder {run.folder}. Epochs logged: {len(run.rows)} (last: {run.last_epoch})."

    settings = [("dataset", config.get("dataset")), ("init", config.get("init")), ("epochs", config.get("epochs")),
                ("batch size per device", config.get("batch_size")), ("devices", ", ".join(config.get("devices", [])) or None),
                ("learning rate / decay", f"{config.get('lr')} / {config.get('lr_decay')}" if config.get("lr") is not None else None),
                ("sparsity", config.get("sparsity")), ("sequence length", config.get("sequence_length")), ("seed", config.get("seed")),
                ("validation metrics", config.get("val_metrics")), ("select metric", run.select),
                ("top-n / last-n", f"{config.get('top_n')} / {config.get('last_n', 1)}"),
                ("train sequences", plan.get("train_sequences")),
                ("steps per epoch / total", f"{plan.get('steps_per_epoch')} / {plan.get('total_steps')}" if plan else None),
                ("project commit", env.get("project_commit")),
                ("command", hr.code(env["command"]) if env.get("command") else None)]
    settings_rows = [[k, v] for k, v in settings if v not in (None, "None / 1", "None")]
    sections = [hr.section(
        "Run settings", hr.table(["setting", "value"], settings_rows),
        hr.paragraph("The full parameter block printed before training is in run_params.txt in the run folder.", note=True))]

    result_rows = []
    for label, epoch in [("epoch 0 (--init model)", 0 if 0 in run.rows else None), ("best checkpoint (rank 1)", run.best_epoch), ("last epoch", run.last_epoch)]:
        if epoch is None or epoch not in run.rows:
            continue
        row = run.rows[epoch]
        result_rows.append([label, str(epoch), fmt(row.get("score")), fmt(row.get("train_loss")), fmt(row.get("val_loss"))]
                           + [fmt(row.get(m)) for m in run.metrics])
    noisy = [f"{METRIC_LABELS.get(m, m)} {fmt(run.noisy_level(m))}" for m in run.metrics]
    result_parts = [hr.table(["", "epoch", f"score ({run.select})", "train loss", "val loss"] + [METRIC_LABELS.get(m, m) for m in run.metrics], result_rows)]
    if noisy:
        result_parts.append(hr.paragraph("Noisy input on the same validation pairs: " + ", ".join(noisy) + ".", note=True))
    sections.append(hr.section("Result", *result_parts))

    kept: list[str] = []
    if run.top:
        kept.append(hr.table(["top-n rank", "epoch", run.select, "file"],
                             [[r.get("rank", ""), r.get("epoch", ""), fmt(r.get("score")), hr.code(r.get("checkpoint", ""))] for r in run.top]))
    else:
        kept.append(hr.paragraph("top_n.csv not found.", note=True))
    last_dir = run.folder / "checkpoints" / "last_n"
    last_files = sorted(last_dir.glob("epoch_*.pth")) if last_dir.is_dir() else []
    kept.append(hr.paragraph(
        "Last-n (most recent epochs, with optimizer state): "
        + (", ".join(p.name for p in last_files) if last_files else "only last.pth (run with --last-n N to keep more)."), note=True))
    sections.append(hr.section("Checkpoints kept", *kept))

    sections.append(hr.section(
        "Findings", hr.paragraph("These are automatic hints from the logs. Check them against the plots before acting on them.", note=True),
        hr.findings(diagnose(run))))

    figures = [hr.figure(title, uri, CAPTIONS.get(title, "")) for title, uri in plots]
    figures += [hr.paragraph(f"Plot skipped: {text}", note=True) for text in failures]
    sections.append(hr.section("Plots", *figures))
    return hr.page(f"Training analysis: {run.folder.name}", subtitle, sections)


def generate(run_dir: Path | str, out_dir: Path | None = None) -> Path:
    run = Run(Path(run_dir).resolve())
    out = out_dir or run.folder / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("Loss: train vs validation", plot_loss, bool(run.series("train_loss", 1)[0].size or run.series("val_loss")[0].size)),
        ("Validation metrics per epoch", plot_metrics, bool(run.metrics or run.has_sdri)),
        ("Learning rate and time per epoch", plot_lr_time, bool(run.series("lr", 1)[0].size)),
        ("Metrics by input SNR", plot_by_snr, bool(run.files_by_epoch)),
        ("Per-file change", plot_per_file, bool(run.files_by_epoch)),
    ]
    plots, failures = [], []
    for title, draw, available in jobs:
        if not available:
            failures.append(f"{title} (no data in the logs)")
            continue
        try:
            uri = draw(run)
            if uri:
                plots.append((title, uri))
            else:
                failures.append(f"{title} (not enough data)")
        except Exception as error:  # one broken figure must not hide the others
            failures.append(f"{title} ({error!r})")
    report = out / "train_report.html"
    report.write_text(report_html(run, plots, failures), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="run folder written by train.py, e.g. runs/online_v1_ft")
    parser.add_argument("--out", type=Path, help="output folder (default <run>/analysis)")
    args = parser.parse_args()
    try:
        report = generate(args.run, args.out)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(str(error))
    print(f"report: {report}")


if __name__ == "__main__":
    main()
