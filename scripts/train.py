#!/usr/bin/env python3
"""Train or fine-tune RNNoise with GPU selection, validation, and top-N checkpoints.

Uses the upstream model definition (rnnoise/torch/rnnoise/rnnoise.py) and the
upstream loss. Checkpoints stay compatible with dump_rnnoise_weights.py.

    python3 scripts/train.py --dataset data/dataset/online_v1 --output runs/online_v1_ft \\
        --gpus 0,1 --epochs 10 --val-metrics pesq,stoi,si_sdr,fwsegsnr --select-metric pesq --top-n 3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import shlex
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rnnoise_metrics as rm  # noqa: E402
import rnnoise_tools as rt  # noqa: E402

FEATURE_DIM = 98
LOSS_METRICS = {"train_loss", "val_loss"}
SELECTABLE = ["auto", "val_loss", "train_loss", "pesq", "stoi", "si_sdr", "si_sdri", "fwsegsnr", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = p.add_argument_group("data")
    data.add_argument("--dataset", type=Path, help="folder made by build_dataset.py (sets the three paths below)")
    data.add_argument("--train-features", type=Path, help="training .f32 (default <dataset>/features/train.f32)")
    data.add_argument("--val-features", type=Path, help="validation .f32 for val_loss (default <dataset>/features/val.f32)")
    data.add_argument("--val-mixes", type=Path, help="mixes.csv with clean/noisy pairs (default <dataset>/val/mixes.csv)")
    data.add_argument("--sequence-length", type=int, default=2000, help="frames per training item (default 2000 = 20 s)")

    model = p.add_argument_group("model")
    model.add_argument("--init", default="pretrained", help="'pretrained' (rnnoise10Gb_15.pth), a .pth path, or 'none' for random init")
    model.add_argument("--cond-size", type=int, default=None, help="default: from --init checkpoint, else 128")
    model.add_argument("--gru-size", type=int, default=None, help="default: from --init checkpoint, else 384")
    model.add_argument("--sparsity", choices=["keep", "schedule", "none"], default="keep",
                       help="keep = keep the zero pattern of --init (default); schedule = upstream --sparse; none = dense")

    opt = p.add_argument_group("optimisation")
    opt.add_argument("--epochs", type=int, default=10)
    opt.add_argument("--batch-size", type=int, default=16, help="sequences per GPU per step (default 16)")
    opt.add_argument("--lr", type=float, default=1e-4, help="default 1e-4 (fine-tune); use 1e-3 from scratch")
    opt.add_argument("--lr-decay", type=float, default=5e-5)
    opt.add_argument("--gamma", type=float, default=0.25, help="perceptual exponent of the gain loss")
    opt.add_argument("--seed", type=int, default=42)

    hw = p.add_argument_group("hardware")
    hw.add_argument("--gpus", default="auto", help="'0', '0,1', 'all', 'cpu', or 'auto' (all visible GPUs, else CPU)")
    hw.add_argument("--num-workers", type=int, default=4, help="DataLoader workers per GPU")
    hw.add_argument("--cpu-procs", type=int, default=1, help=argparse.SUPPRESS)

    val = p.add_argument_group("validation and checkpoints")
    val.add_argument("--output", type=Path, required=True, help="run folder, e.g. runs/online_v1_ft")
    val.add_argument("--val-metrics", default="none", help="none, all, or a list: pesq,stoi,si_sdr,fwsegsnr,dnsmos")
    val.add_argument("--val-every", type=int, default=1, help="run validation every N epochs (and always on the last)")
    val.add_argument("--val-max-files", type=int, default=0, help="score at most N val mixes per epoch (0 = all)")
    val.add_argument("--save-val-audio", action="store_true", help="keep denoised val wavs for every validated epoch")
    val.add_argument("--no-baseline", action="store_true", help="skip validating the --init model as epoch 0")
    val.add_argument("--dnsmos-onnx", type=Path, default=rt.default_dnsmos_path())
    val.add_argument("--select-metric", choices=SELECTABLE, default="auto",
                     help="metric that ranks checkpoints (auto: pesq if requested, else val_loss, else train_loss)")
    val.add_argument("--top-n", type=int, default=3, help="keep the N best checkpoints by --select-metric")
    val.add_argument("--save-every", type=int, default=0, help="also keep every N-th epoch checkpoint (0 = off)")
    val.add_argument("--last-n", type=int, default=1,
                     help="keep the N most recent epochs in checkpoints/last_n/ (with optimizer state, usable by --resume); "
                          "last.pth is always the newest. 1 = last.pth only (default)")
    val.add_argument("--no-plots", action="store_true", help="skip train_report.html (analysis plots and report) written at the end of training")
    val.add_argument("--patience", type=int, default=0,
                     help="stop training when the best checkpoint has not changed for N validated epochs (0 = off, train every epoch). "
                          "Needs a validation metric in --select-metric, not train_loss")
    val.add_argument("--resume", type=Path, help="continue from <run>/checkpoints/last.pth")
    val.add_argument("--rnnoise-dir", type=Path, default=rt.default_rnnoise_dir())
    return p.parse_args()


def resolve_args(args: argparse.Namespace) -> None:
    args.rnnoise_dir = rt.check_rnnoise_dir(args.rnnoise_dir)
    if args.dataset is not None:
        ds = args.dataset.resolve()
        if not ds.is_dir():
            sys.exit(f"--dataset {ds} does not exist")
        args.train_features = args.train_features or ds / "features" / "train.f32"
        if args.val_features is None and (ds / "features" / "val.f32").is_file():
            args.val_features = ds / "features" / "val.f32"
        if args.val_mixes is None and (ds / "val" / "mixes.csv").is_file():
            args.val_mixes = ds / "val" / "mixes.csv"
    if args.train_features is None or not Path(args.train_features).is_file():
        sys.exit(f"training features not found: {args.train_features}. Pass --dataset or --train-features.")
    args.metrics = rm.parse_metric_list(args.val_metrics)
    if args.metrics and (args.val_mixes is None or not Path(args.val_mixes).is_file()):
        sys.exit("--val-metrics needs clean/noisy pairs. Pass --val-mixes or a --dataset with val/mixes.csv.")
    if "dnsmos" in args.metrics and not Path(args.dnsmos_onnx).is_file():
        sys.exit(f"--val-metrics includes dnsmos but {args.dnsmos_onnx} is missing (see README, DNSMOS).")
    if args.select_metric == "auto":
        if "pesq" in args.metrics:
            args.select_metric = "pesq"
        elif args.metrics:
            args.select_metric = rm.METRIC_COLUMNS[args.metrics[0]][0]
        elif args.val_features is not None:
            args.select_metric = "val_loss"
        else:
            args.select_metric = "train_loss"
    needs = {"pesq": "pesq", "stoi": "stoi", "si_sdr": "si_sdr", "si_sdri": "si_sdr", "fwsegsnr": "fwsegsnr",
             "dnsmos_sig": "dnsmos", "dnsmos_bak": "dnsmos", "dnsmos_ovrl": "dnsmos"}
    if args.select_metric in needs and needs[args.select_metric] not in args.metrics:
        sys.exit(f"--select-metric {args.select_metric} needs '{needs[args.select_metric]}' in --val-metrics")
    if args.patience < 0:
        sys.exit("--patience must be 0 or more")
    if args.patience > 0 and args.select_metric == "train_loss":
        sys.exit("--patience needs a validation metric (--select-metric val_loss, pesq, ...). train_loss cannot show overfitting.")
    if args.select_metric == "val_loss" and args.val_features is None:
        sys.exit("--select-metric val_loss needs --val-features (or a dataset with features/val.f32)")
    if args.init == "pretrained":
        args.init_path = args.rnnoise_dir / "models" / "rnnoise10Gb_15.pth"
        if not args.init_path.is_file():
            sys.exit(f"{args.init_path} not found. Run ./autogen.sh in {args.rnnoise_dir}.")
    elif args.init == "none":
        args.init_path = None
    else:
        args.init_path = Path(args.init).resolve()
        if not args.init_path.is_file():
            sys.exit(f"--init checkpoint not found: {args.init_path}")
    if args.top_n < 1:
        sys.exit("--top-n must be at least 1")
    if args.last_n < 1:
        sys.exit("--last-n must be at least 1")


def resolve_devices(args: argparse.Namespace) -> list[str]:
    import torch

    spec = args.gpus.strip().lower()
    count = torch.cuda.device_count()
    if spec == "cpu" or (spec == "auto" and count == 0):
        return ["cpu"] * max(1, args.cpu_procs)
    if count == 0:
        sys.exit(f"--gpus {args.gpus} requested but PyTorch sees no CUDA device")
    if spec in ("auto", "all"):
        ids = list(range(count))
    else:
        try:
            ids = [int(part) for part in spec.split(",") if part.strip() != ""]
        except ValueError:
            sys.exit(f"--gpus must be like '0', '0,1', 'all', or 'cpu' (got {args.gpus})")
        bad = [i for i in ids if i < 0 or i >= count]
        if bad or not ids:
            sys.exit(f"GPU id(s) {bad or ids} not available; this machine has {count} GPU(s): 0..{count - 1}")
    return [f"cuda:{i}" for i in ids]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# ------------------------------------------------------- run parameters (printed before kickoff)


def short_git(path: Path, pathspec: list[str] | None = None, dirty: bool = True) -> str:
    def run(*cmd: str):
        return subprocess.run(["git", "-C", str(path), *cmd], capture_output=True, text=True, timeout=10)

    try:
        head = run("rev-parse", "--short=12", "HEAD")
        if head.returncode != 0:
            return "unknown (not a git checkout)"
        text = head.stdout.strip()
        if dirty and run("status", "--porcelain", "--", *(pathspec or [])).stdout.strip():
            text += " (+ local changes)"
        return text
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def environment_info(args: argparse.Namespace, devices: list[str]) -> dict:
    import torch

    gpus = []
    for device in devices:
        if device.startswith("cuda"):
            props = torch.cuda.get_device_properties(int(device.split(":")[1]))
            gpus.append(f"{device}: {props.name}, {props.total_memory / 2 ** 30:.0f} GiB")
        else:
            gpus.append(device)
    project = Path(__file__).resolve().parent.parent
    return {
        "started": datetime.now().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "working_directory": os.getcwd(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda or "none",
        "devices": gpus,
        "project_commit": short_git(project, ["scripts", "requirements.txt"]),
        "rnnoise_commit": short_git(args.rnnoise_dir, dirty=False),
    }


def run_plan(args: argparse.Namespace, world: int) -> dict:
    """Numbers derived from the arguments and the data files, without starting training."""

    def sequences(path) -> int:
        if path is None or not Path(path).is_file():
            return 0
        return (Path(path).stat().st_size // 4) // args.sequence_length // FEATURE_DIM

    train = sequences(args.train_features)
    steps = (train // world) // args.batch_size
    total_steps = steps * args.epochs
    init_kwargs: dict = {}
    init_error = ""
    if args.init_path is not None:
        try:
            init_kwargs = dict(rt.torch_load(args.init_path).get("model_kwargs", {}))
        except Exception as error:  # reported in the banner; the worker will fail with the same error
            init_error = repr(error)
    val_pairs = 0
    if args.metrics and args.val_mixes is not None:
        with Path(args.val_mixes).open() as handle:
            val_pairs = sum(1 for _ in csv.DictReader(handle))
        if args.val_max_files > 0:
            val_pairs = min(val_pairs, args.val_max_files)
    dataset_summary = None
    if args.dataset is not None and (args.dataset / "dataset.json").is_file():
        dataset_summary = json.loads((args.dataset / "dataset.json").read_text()).get("counts")
    seconds_per_sequence = args.sequence_length / 100
    return {
        "world_size": world,
        "train_sequences": train,
        "val_sequences": sequences(args.val_features),
        "val_pairs": val_pairs,
        "sequence_seconds": seconds_per_sequence,
        "train_hours": train * seconds_per_sequence / 3600,
        "sequences_per_step": args.batch_size * world,
        "steps_per_epoch": steps,
        "sequences_left_out_per_epoch": train - steps * args.batch_size * world,
        "total_steps": total_steps,
        "final_learning_rate": args.lr / (1 + args.lr_decay * total_steps),
        "cond_size": args.cond_size or init_kwargs.get("cond_size", 128),
        "gru_size": args.gru_size or init_kwargs.get("gru_size", 384),
        "init_error": init_error,
        "baseline_epoch_0": bool(
            args.resume is None and not args.no_baseline and (args.metrics or args.val_features is not None) and args.init_path is not None
        ),
        "dataset_summary": dataset_summary,
    }


def describe_run(args: argparse.Namespace, devices: list[str], env: dict, plan: dict) -> str:
    """Every training parameter in one block, so a run can be checked before it consumes GPU hours."""
    shown: set[str] = {"metrics", "init_path", "cond_size", "gru_size"}

    def a(label: str, key: str, note: str = "") -> tuple[str, str]:
        shown.add(key)
        value = getattr(args, key)
        if isinstance(value, bool):
            text = "yes" if value else "no"
        elif value is None or value == "":
            text = "-"
        else:
            text = str(value)
        return label, f"{text}  {note}".rstrip()

    higher = "lower" if args.select_metric in LOSS_METRICS else "higher"
    sections = [
        ("run", [
            ("started", env["started"]), ("host", env["host"]), ("command", env["command"]),
            ("directory", env["working_directory"]), a("output folder", "output"), a("resume from", "resume"),
        ]),
        ("software", [
            ("python", env["python"]), ("torch", f"{env['torch']} (CUDA {env['cuda_runtime']})"),
            ("project commit", env["project_commit"]), ("rnnoise commit", env["rnnoise_commit"]), a("rnnoise folder", "rnnoise_dir"),
        ]),
        ("data", [
            a("dataset", "dataset"),
            a("train features", "train_features",
              f"({plan['train_sequences']} sequences of {plan['sequence_seconds']:.0f} s = {plan['train_hours']:.2f} h per pass)"),
            a("val features", "val_features", f"({plan['val_sequences']} sequences, for val_loss)"),
            a("val mixes", "val_mixes", f"({plan['val_pairs']} clean/noisy pairs scored)" if args.metrics else ""),
            a("sequence length", "sequence_length", f"frames ({plan['sequence_seconds']:.0f} s)"),
            ("file split", json.dumps(plan["dataset_summary"]) if plan["dataset_summary"] else "-"),
        ]),
        ("model", [
            a("init", "init", f"-> {args.init_path}" if args.init_path is not None else "(random weights)"),
            ("cond size", f"{plan['cond_size']}" + ("  (from --init, else 128)" if args.cond_size is None else "")),
            ("gru size", f"{plan['gru_size']}" + ("  (from --init, else 384)" if args.gru_size is None else "")),
            a("sparsity", "sparsity"),
        ]),
        ("optimisation", [
            a("epochs", "epochs"), a("batch size", "batch_size", "per device"),
            a("learning rate", "lr", f"(about {plan['final_learning_rate']:.2e} at the last step)"),
            a("lr decay", "lr_decay", "per step"), a("gamma", "gamma"), a("seed", "seed"),
        ]),
        ("plan", [
            ("devices", ", ".join(env["devices"])),
            ("per step", f"{plan['sequences_per_step']} sequences ({args.batch_size} x {plan['world_size']} device(s))"),
            ("steps per epoch", str(plan["steps_per_epoch"])),
            ("total steps", f"{plan['total_steps']} ({args.epochs} epochs)"),
            ("left out per epoch", f"{plan['sequences_left_out_per_epoch']} sequences (incomplete last batch is dropped)"),
            ("epoch 0 baseline", "yes, the --init model is validated before training" if plan["baseline_epoch_0"] else "no"),
        ]),
        ("hardware", [a("gpus", "gpus"), a("data workers", "num_workers", "per device"), a("cpu procs", "cpu_procs")]),
        ("validation", [
            a("val metrics", "val_metrics", f"-> {', '.join(args.metrics) or 'none (val_loss only)'}"),
            a("validate every", "val_every", "epoch(s), and always on the last"),
            a("val max files", "val_max_files", "(0 = all)"), a("save val audio", "save_val_audio"),
            a("skip baseline", "no_baseline"), a("dnsmos model", "dnsmos_onnx"),
        ]),
        ("checkpoints", [
            a("select metric", "select_metric", f"({higher} is better)"),
            a("top-n", "top_n", f"best epochs by {args.select_metric} -> checkpoints/epoch_XXX.pth, best.pth = rank 1"),
            a("last-n", "last_n",
              "most recent epochs -> checkpoints/last_n/epoch_XXX.pth, last.pth = newest" if args.last_n > 1 else "(last.pth only)"),
            a("save every", "save_every", "(0 = off)"),
            a("patience", "patience", "(0 = off, train every epoch)" if args.patience == 0 else "epochs without a new best before stopping"),
            ("analysis plots", "off (--no-plots)" if args.no_plots else "on: <output>/analysis/train_report.html at the end"),
        ]),
    ]
    shown.add("no_plots")
    rest = [(k.replace("_", " "), str(v)) for k, v in sorted(vars(args).items()) if k not in shown]
    if rest:
        sections.append(("other", rest))
    warnings = []
    if plan["steps_per_epoch"] == 0:
        warnings.append(f"{plan['train_sequences']} training sequences cannot fill one batch of {args.batch_size} x {plan['world_size']} device(s). "
                        "Lower --batch-size or build more sequences. Training will stop.")
    if plan["init_error"]:
        warnings.append(f"the --init checkpoint could not be read: {plan['init_error']}")
    if args.val_features is None and not args.metrics:
        warnings.append("no validation data: checkpoints are ranked by train_loss, which cannot show overfitting.")
    width = 22
    lines = ["=" * 30 + " training run " + "=" * 30]
    for title, rows in sections:
        lines.append(f"[{title}]")
        lines.extend(f"  {label:<{width}} {value}" for label, value in rows)
    if warnings:
        lines.append("[warnings]")
        lines.extend(f"  ! {text}" for text in warnings)
    lines.append("=" * 74)
    return "\n".join(lines)


# ------------------------------------------------------------------ training


class FeatureDataset:
    def __init__(self, path: Path, sequence_length: int) -> None:
        data = np.memmap(path, dtype="float32", mode="r")
        self.count = data.shape[0] // sequence_length // FEATURE_DIM
        self.data = np.reshape(data[: self.count * sequence_length * FEATURE_DIM], (self.count, sequence_length, FEATURE_DIM))

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int):
        item = self.data[index]
        return item[:, :65].copy(), item[:, 65:-1].copy(), item[:, -1:].copy()


def compute_loss(model, features, gain, vad, states, gamma):
    import torch

    pred_gain, pred_vad, states = model(features, states=states)
    gain = gain[:, 3:-1, :]
    vad = vad[:, 3:-1, :]
    target = torch.clamp(gain, min=0)
    target = target * (torch.tanh(8 * target) ** 2)
    mask = torch.clamp(gain + 1, max=1)
    err = pred_gain ** gamma - target ** gamma
    gain_loss = torch.mean((1 + 5.0 * vad) * mask * (err ** 2))
    vad_loss = torch.mean(torch.abs(2 * vad - 1) * (-vad * torch.log(0.01 + pred_vad) - (1 - vad) * torch.log(1.01 - pred_vad)))
    return gain_loss + 0.001 * vad_loss, gain_loss, vad_loss, states


def slim_checkpoint(module, model_kwargs: dict, epoch: int, extra: dict) -> dict:
    state = {k: v.detach().cpu() for k, v in module.state_dict().items()}
    return {"model_args": (), "model_kwargs": dict(model_kwargs), "state_dict": state, "epoch": epoch, **extra}


class Validator:
    """Runs on rank 0 only: validation loss and audio metrics on clean/noisy pairs."""

    def __init__(self, args: argparse.Namespace, device) -> None:
        self.args = args
        self.device = device
        self.out = args.output
        self.val_loader = None
        if args.val_features is not None:
            import torch

            dataset = FeatureDataset(args.val_features, args.sequence_length)
            if len(dataset) == 0:
                sys.exit(f"{args.val_features} holds no complete {args.sequence_length}-frame sequence")
            self.val_loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        self.pairs = []
        self.dnsmos = None
        self.baseline: dict[str, dict[str, float]] = {}
        if args.metrics:
            base = Path(args.val_mixes).resolve().parent
            with Path(args.val_mixes).open() as handle:
                rows = list(csv.DictReader(handle))
            if args.val_max_files > 0:
                rows = rows[: args.val_max_files]
            for row in rows:
                clean_path = (base / row["clean"]).resolve()
                noisy_path = (base / row["noisy"]).resolve()
                self.pairs.append({
                    "id": row["id"], "snr_db": row.get("snr_db", ""),
                    "clean_path": clean_path, "noisy_path": noisy_path,
                    "clean": rt.load_audio(clean_path), "noisy": rt.load_audio(noisy_path),
                })
            if "dnsmos" in args.metrics:
                self.dnsmos = rm.Dnsmos(args.dnsmos_onnx)
            print(f"validation metrics {args.metrics} on {len(self.pairs)} clean/noisy pairs from {args.val_mixes}")
        self.metric_columns = [c for m in args.metrics for c in rm.METRIC_COLUMNS[m]]

    def loss(self, module) -> dict[str, float]:
        if self.val_loader is None:
            return {}
        import torch

        module.eval()
        totals = np.zeros(3)
        batches = 0
        with torch.no_grad():
            for features, gain, vad in self.val_loader:
                loss, gain_loss, vad_loss, _ = compute_loss(
                    module, features.to(self.device), gain.to(self.device), vad.to(self.device), None, self.args.gamma
                )
                totals += [loss.item(), gain_loss.item(), vad_loss.item()]
                batches += 1
        module.train()
        totals /= max(batches, 1)
        return {"val_loss": totals[0], "val_gain_loss": totals[1], "val_vad_loss": totals[2]}

    def audio(self, module, model_kwargs: dict, epoch: int) -> tuple[dict[str, float], list[dict]]:
        if not self.pairs:
            return {}, []
        import torch

        work = self.out / ".val_build"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        ckpt = work / "model.pth"
        torch.save(slim_checkpoint(module, model_kwargs, epoch, {}), ckpt)
        c_dir = rt.export_checkpoint(ckpt, self.args.rnnoise_dir, work / "export")
        binary = rt.build_denoiser(self.args.rnnoise_dir, c_dir, work / "build")
        audio_dir = self.out / "val_audio" / f"epoch_{epoch:03d}"
        rows = []
        for pair in self.pairs:
            enhanced = rt.denoise_array(binary, pair["noisy"])
            enhanced_path = ""
            if self.args.save_val_audio:
                enhanced_path = audio_dir / f"{pair['id']}.wav"
                rt.write_wav(enhanced_path, enhanced)
            scores = rm.score(self.args.metrics, enhanced, rt.SAMPLE_RATE, pair["clean"], self.dnsmos)
            if pair["id"] not in self.baseline:
                self.baseline[pair["id"]] = rm.score(self.args.metrics, pair["noisy"], rt.SAMPLE_RATE, pair["clean"], self.dnsmos)
            base = self.baseline[pair["id"]]
            row = {
                "epoch": epoch, "id": pair["id"], "snr_db": pair["snr_db"],
                "clean": str(pair["clean_path"]), "noisy": str(pair["noisy_path"]), "enhanced": str(enhanced_path),
            }
            for column in self.metric_columns:
                row[column] = scores.get(column, float("nan"))
                row[f"{column}_noisy"] = base.get(column, float("nan"))
            if "si_sdr" in scores:
                row["si_sdri"] = scores["si_sdr"] - base.get("si_sdr", float("nan"))
            rows.append(row)
        shutil.rmtree(work, ignore_errors=True)
        columns = self.metric_columns + (["si_sdri"] if "si_sdr" in self.args.metrics else [])
        means = rm.mean_scores(rows, columns)
        means.update(rm.mean_scores(rows, [f"{c}_noisy" for c in self.metric_columns]))
        return means, rows


def better(metric: str, a: float, b: float) -> bool:
    return a < b if metric in LOSS_METRICS else a > b


class CheckpointKeeper:
    def __init__(self, args: argparse.Namespace, state: dict | None) -> None:
        self.dir = args.output / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.metric = args.select_metric
        self.top_n = args.top_n
        self.save_every = args.save_every
        self.entries: list[dict] = state.get("entries", []) if state else []

    def _path(self, epoch: int) -> Path:
        return self.dir / f"epoch_{epoch:03d}.pth"

    def consider(self, epoch: int, score: float, ckpt: dict, summary: dict) -> str:
        import torch

        kept_by_schedule = self.save_every > 0 and epoch > 0 and epoch % self.save_every == 0
        if kept_by_schedule:
            torch.save(ckpt, self._path(epoch))
        if score is None or not math.isfinite(score):
            return "saved (every)" if kept_by_schedule else ""
        candidates = self.entries + [{"epoch": epoch, "score": score, "summary": summary}]
        ranked = sorted(candidates, key=lambda e: e["score"], reverse=self.metric not in LOSS_METRICS)
        keep = ranked[: self.top_n]
        status = ""
        if any(e["epoch"] == epoch for e in keep):
            torch.save(ckpt, self._path(epoch))
            status = f"top-{self.top_n}"
        for entry in ranked[self.top_n :]:
            schedule = self.save_every > 0 and entry["epoch"] > 0 and entry["epoch"] % self.save_every == 0
            if not schedule:
                self._path(entry["epoch"]).unlink(missing_ok=True)
        self.entries = keep
        best = keep[0]
        if self._path(best["epoch"]).is_file():
            shutil.copy2(self._path(best["epoch"]), self.dir / "best.pth")
        self.write_csv()
        return status

    def write_csv(self) -> None:
        columns = ["rank", "epoch", "select_metric", "score", "checkpoint"]
        extra = sorted({k for e in self.entries for k in e["summary"]})
        with (self.out_csv).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns + extra)
            for rank, entry in enumerate(self.entries, start=1):
                writer.writerow([rank, entry["epoch"], self.metric, f"{entry['score']:.6f}", str(self._path(entry["epoch"]))]
                                + [fmt(entry["summary"].get(k, "")) for k in extra])

    @property
    def out_csv(self) -> Path:
        return self.dir.parent / "top_n.csv"


class LastNKeeper:
    """Keeps the N most recent epoch checkpoints in <checkpoints>/last_n/, whatever their score."""

    def __init__(self, checkpoint_dir: Path, last_n: int) -> None:
        self.dir = checkpoint_dir / "last_n"
        self.last_n = last_n

    def path(self, epoch: int) -> Path:
        return self.dir / f"epoch_{epoch:03d}.pth"

    def epochs(self) -> list[int]:
        found = []
        for path in self.dir.glob("epoch_*.pth") if self.dir.is_dir() else []:
            try:
                found.append(int(path.stem.split("_")[1]))
            except (IndexError, ValueError):
                continue
        return sorted(found)

    def discard_from(self, epoch: int) -> None:
        """Remove files of epochs that a resumed run is about to train again."""
        for old in self.epochs():
            if old >= epoch:
                self.path(old).unlink(missing_ok=True)

    def record(self, epoch: int, source: Path) -> None:
        if self.last_n <= 1:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        target = self.path(epoch)
        partial = target.with_suffix(".tmp")
        shutil.copy2(source, partial)
        os.replace(partial, target)
        for old in self.epochs()[: -self.last_n]:
            self.path(old).unlink(missing_ok=True)


def fmt(value) -> str:
    if isinstance(value, float):
        return "" if not math.isfinite(value) else f"{value:.6f}"
    return str(value)


class CsvLog:
    def __init__(self, path: Path, columns: list[str]) -> None:
        self.path = path
        if path.is_file() and path.stat().st_size > 0:
            with path.open() as handle:
                header = next(csv.reader(handle), None)
            self.columns = header or columns
        else:
            self.columns = columns
            with path.open("w", newline="") as handle:
                csv.writer(handle).writerow(columns)

    def write(self, rows: list[dict]) -> None:
        with self.path.open("a", newline="") as handle:
            writer = csv.writer(handle)
            for row in rows:
                writer.writerow([fmt(row.get(c, "")) for c in self.columns])


def should_stop(epoch: int, best_epoch: int | None, patience: int, val_every: int, last_epoch: int) -> bool:
    """True when the best checkpoint is `patience` validated epochs old and training has not reached the last epoch."""
    if patience <= 0 or best_epoch is None or epoch >= last_epoch:
        return False
    return epoch - best_epoch >= patience * val_every


def worker(rank: int, args: argparse.Namespace, devices: list[str], port: int) -> None:
    import torch
    import torch.distributed as dist

    world = len(devices)
    device = torch.device(devices[rank])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    elif world > 1:
        torch.set_num_threads(max(1, (os.cpu_count() or 1) // world))
    if world > 1:
        dist.init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo",
            init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world, timeout=timedelta(hours=3),
        )
    main_rank = rank == 0
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    sys.path.insert(0, str(args.rnnoise_dir / "torch" / "rnnoise"))
    import rnnoise as upstream  # noqa: E402

    init = rt.torch_load(args.init_path) if args.init_path is not None else None
    kwargs = dict(init.get("model_kwargs", {})) if init else {}
    kwargs["cond_size"] = args.cond_size or kwargs.get("cond_size", 128)
    kwargs["gru_size"] = args.gru_size or kwargs.get("gru_size", 384)
    model = upstream.RNNoise(**kwargs)
    if init is not None:
        missing, unexpected = model.load_state_dict(init["state_dict"], strict=False)
        if main_rank and (missing or unexpected):
            print(f"warning: init checkpoint mismatch. missing={missing} unexpected={unexpected}")

    masks = {}
    if args.sparsity == "keep" and init is not None:
        for name, param in model.named_parameters():
            if name.startswith("gru") and "weight" in name:
                mask = (param.detach() != 0).float()
                if float((mask == 0).float().mean()) > 0.05:
                    masks[name] = mask
    model.to(device)
    masks = {k: v.to(device) for k, v in masks.items()}
    params = dict(model.named_parameters())

    dataset = FeatureDataset(args.train_features, args.sequence_length)
    sampler = None
    if world > 1:
        sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, drop_last=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
    )
    if len(loader) == 0:
        sys.exit(f"{len(dataset)} training sequences cannot fill one batch of {args.batch_size} x {world} device(s). "
                 "Lower --batch-size or dump more sequences.")

    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=[0.8, 0.98], eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1 / (1 + args.lr_decay * step))

    start_epoch = 1
    resume_state = None
    if args.resume is not None:
        resume_state = rt.torch_load(args.resume)
        model.load_state_dict(resume_state["state_dict"])
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        start_epoch = int(resume_state["epoch"]) + 1
        if main_rank:
            print(f"resumed from {args.resume} at epoch {start_epoch}")

    validator = keeper = last_keeper = log = val_log = None
    if main_rank:
        validator = Validator(args, device)
        keeper = CheckpointKeeper(args, resume_state.get("keeper") if resume_state else None)
        last_keeper = LastNKeeper(keeper.dir, args.last_n)
        if resume_state is not None:
            last_keeper.discard_from(start_epoch)
        metric_cols = validator.metric_columns + (["si_sdri"] if "si_sdr" in args.metrics else [])
        log = CsvLog(args.output / "train_log.csv",
                     ["epoch", "lr", "train_loss", "train_gain_loss", "train_vad_loss", "val_loss", "val_gain_loss", "val_vad_loss"]
                     + metric_cols + [f"{c}_noisy" for c in validator.metric_columns]
                     + ["select_metric", "score", "checkpoint_status", "epoch_seconds", "val_seconds"])
        if args.metrics:
            val_log = CsvLog(args.output / "val_metrics_per_file.csv",
                             ["epoch", "id", "snr_db"] + metric_cols + [f"{c}_noisy" for c in validator.metric_columns] + ["clean", "noisy", "enhanced"])
        steps = len(loader)
        print(f"devices: {', '.join(devices)} | train sequences: {len(dataset)} | "
              f"batch {args.batch_size} per device, {args.batch_size * world} per step | {steps} steps per epoch")
        print(f"select metric: {args.select_metric} ({'lower' if args.select_metric in LOSS_METRICS else 'higher'} is better), top-{args.top_n}, last-{args.last_n}")
        print(f"checkpoints: {keeper.dir}")

    def validate(epoch: int, train_stats: dict, epoch_seconds: float, force: bool) -> None:
        start = time.time()
        summary: dict = dict(train_stats)
        due = force or epoch == 0 or epoch % args.val_every == 0
        file_rows = []
        if due:
            summary.update(validator.loss(model))
            means, file_rows = validator.audio(model, kwargs, epoch)
            summary.update(means)
        score = summary.get(args.select_metric)
        extra = {k: float(v) for k, v in summary.items() if isinstance(v, (int, float))}
        ckpt = slim_checkpoint(model, kwargs, epoch, {"loss": float(summary.get("train_loss", float("nan"))), "val": extra})
        status = keeper.consider(epoch, score, ckpt, extra) if (due or args.select_metric == "train_loss") else ""
        summary.update({"epoch": epoch, "select_metric": args.select_metric, "score": score if score is not None else "",
                        "checkpoint_status": status, "epoch_seconds": round(epoch_seconds, 1), "val_seconds": round(time.time() - start, 1)})
        log.write([summary])
        if val_log is not None and file_rows:
            val_log.write(file_rows)
        shown = {k: summary[k] for k in ["train_loss", "val_loss", *validator.metric_columns, "si_sdri"] if k in summary}
        text = "  ".join(f"{k}={v:.4f}" for k, v in shown.items() if isinstance(v, float) and math.isfinite(v))
        print(f"[epoch {epoch}] {text}  {args.select_metric}={fmt(score) if score is not None else 'n/a'}  {status}".rstrip())

    if main_rank and start_epoch == 1 and not args.no_baseline and (args.metrics or args.val_features is not None) and args.init_path is not None:
        print("validating the --init model as epoch 0 (baseline)")
        validate(0, {"lr": args.lr}, 0.0, force=True)
    if world > 1:
        dist.barrier()

    from tqdm import tqdm

    states = None
    stopped_early = None
    for epoch in range(start_epoch, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        net.train()
        sums = torch.zeros(3, device=device)
        count = torch.zeros(1, device=device)
        start = time.time()
        bar = tqdm(loader, unit="batch", desc=f"epoch {epoch}/{args.epochs}", disable=not main_rank, dynamic_ncols=True)
        for features, gain, vad in bar:
            features = features.to(device, non_blocking=True)
            gain = gain.to(device, non_blocking=True)
            vad = vad.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss, gain_loss, vad_loss, states = compute_loss(net, features, gain, vad, states, args.gamma)
            states = [s.detach() for s in states]
            loss.backward()
            optimizer.step()
            if args.sparsity == "schedule":
                model.sparsify()
            elif masks:
                with torch.no_grad():
                    for name, mask in masks.items():
                        params[name].mul_(mask)
            scheduler.step()
            sums += torch.stack([loss.detach(), gain_loss.detach(), vad_loss.detach()])
            count += 1
            if main_rank:
                bar.set_postfix(loss=f"{(sums[0] / count).item():.5f}")
        if world > 1:
            dist.all_reduce(sums)
            dist.all_reduce(count)
        stats = (sums / count).tolist()
        epoch_seconds = time.time() - start
        if main_rank:
            train_stats = {"lr": optimizer.param_groups[0]["lr"], "train_loss": stats[0], "train_gain_loss": stats[1], "train_vad_loss": stats[2]}
            validate(epoch, train_stats, epoch_seconds, force=epoch == args.epochs)
            last = slim_checkpoint(model, kwargs, epoch, {"loss": stats[0]})
            last.update({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                         "keeper": {"entries": keeper.entries}})
            torch.save(last, keeper.dir / "last.pth")
            last_keeper.record(epoch, keeper.dir / "last.pth")
            best_epoch = keeper.entries[0]["epoch"] if keeper.entries else None
            stop = should_stop(epoch, best_epoch, args.patience, args.val_every, args.epochs)
            if stop:
                print(f"early stop after epoch {epoch}: no new best {args.select_metric} since epoch {best_epoch} "
                      f"({args.patience} validated epoch(s) without improvement)")
        else:
            stop = False
        if world > 1:
            flag = torch.tensor([1.0 if stop else 0.0], device=device)
            dist.broadcast(flag, src=0)
            stop = bool(flag.item())
            dist.barrier()
        if stop:
            stopped_early = epoch
            break

    if main_rank:
        if stopped_early is not None:
            print(f"\nstopped early at epoch {stopped_early} of {args.epochs} (--patience {args.patience})")
        print(f"\ndone. run folder: {args.output}")
        print(f"  best checkpoint: {keeper.dir / 'best.pth'}")
        print(f"  ranking:         {keeper.out_csv}")
        if args.last_n > 1:
            print(f"  last {args.last_n} epochs:   {last_keeper.dir}")
        print(f"  per-epoch log:   {args.output / 'train_log.csv'}")
        print(f"  run parameters:  {args.output / 'run_params.txt'}")
        if args.metrics:
            print(f"  per-file scores: {args.output / 'val_metrics_per_file.csv'}")
        if not args.no_plots:
            try:
                import plot_run

                print(f"  analysis:        {plot_run.generate(args.output)}")
            except ImportError as error:
                print(f"  analysis plots skipped ({error}). To enable: python3 -m pip install matplotlib")
            except Exception as error:  # plots must never turn a finished run into a failure
                print(f"  analysis plots failed: {error!r}. Retry with: python3 scripts/plot_run.py {args.output}")
    if world > 1:
        dist.destroy_process_group()


def main() -> None:
    args = parse_args()
    resolve_args(args)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "train_log.csv").is_file() and args.resume is None:
        sys.exit(f"{args.output} already has a train_log.csv. Use a new --output or pass --resume {args.output}/checkpoints/last.pth.")
    devices = resolve_devices(args)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config["devices"] = devices
    env = environment_info(args, devices)
    plan = run_plan(args, len(devices))
    config["dataset_summary"] = plan["dataset_summary"]
    config["environment"] = env
    config["plan"] = plan
    banner = describe_run(args, devices, env, plan)
    print(banner, flush=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    with (args.output / "run_params.txt").open("a" if args.resume is not None else "w") as handle:
        handle.write(banner + "\n")
    port = free_port()
    if len(devices) > 1:
        import torch.multiprocessing as mp

        mp.spawn(worker, args=(args, devices, port), nprocs=len(devices), join=True)
    else:
        worker(0, args, devices, port)


if __name__ == "__main__":
    main()
