"""Shared helpers: paths, audio I/O, checkpoint export, and denoiser builds.

Every model (the released weights or any training checkpoint) is turned into
its own standalone `rnnoise_demo` binary under `.cache/`. The upstream
`rnnoise/src/rnnoise_data.c` is never overwritten.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 48000
FRAME_SIZE = 480
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus", ".webm", ".wma"}

LIB_SOURCES = [
    "denoise.c",
    "rnn.c",
    "pitch.c",
    "kiss_fft.c",
    "celt_lpc.c",
    "nnet.c",
    "nnet_default.c",
    "parse_lpcnet_weights.c",
    "rnnoise_tables.c",
]


def default_rnnoise_dir() -> Path:
    env = os.environ.get("RNNOISE")
    return Path(env) if env else REPO_ROOT / "rnnoise"


def default_cache_dir() -> Path:
    return REPO_ROOT / ".cache"


def default_dnsmos_path() -> Path:
    return REPO_ROOT / "models" / "dnsmos" / "sig_bak_ovr.onnx"


def check_rnnoise_dir(rnnoise_dir: Path) -> Path:
    rnnoise_dir = rnnoise_dir.resolve()
    needed = [rnnoise_dir / "src" / "denoise.c", rnnoise_dir / "torch" / "rnnoise" / "rnnoise.py"]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        sys.exit(
            f"{rnnoise_dir} does not look like an RNNoise checkout (missing {', '.join(missing)}). "
            "Pass --rnnoise-dir or set RNNOISE."
        )
    return rnnoise_dir


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} is not on PATH. Install ffmpeg, then rerun this command.")


def list_audio(path: Path, recursive: bool = True) -> list[Path]:
    if path.is_file():
        return [path]
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)


def probe_sample_rate(path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate", "-of", "default=nw=1:nk=1", str(path),
        ],
        capture_output=True, text=True,
    )
    try:
        return int(result.stdout.strip().splitlines()[0])
    except (IndexError, ValueError):
        return SAMPLE_RATE


def load_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any ffmpeg-readable file to mono float in [-1, 1] at `sample_rate`."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path)) as handle:
                if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) == (1, 2, sample_rate):
                    return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        except (wave.Error, EOFError):
            pass
    result = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sample_rate),
            "-f", "s16le", "-acodec", "pcm_s16le", "-",
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {path}: {result.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(result.stdout, dtype=np.int16).astype(np.float64) / 32768.0


def to_int16(audio: np.ndarray) -> np.ndarray:
    return np.round(np.clip(audio, -1.0, 32767.0 / 32768.0) * 32768.0).astype(np.int16)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE, out_rate: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = to_int16(audio).tobytes()
    target = out_rate or sample_rate
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "s16le", "-ar", str(sample_rate), "-ac", "1",
            "-i", "-", "-ar", str(target), "-acodec", "pcm_s16le", str(path),
        ],
        input=pcm, capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg could not write {path}: {result.stderr.decode(errors='replace').strip()}")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def torch_load(path: Path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


# ---------------------------------------------------------------- model sources


def pretrained_c_dir(rnnoise_dir: Path, cache_dir: Path) -> Path:
    """Directory holding the released rnnoise_data.c/.h.

    Extracted from the model tarball that autogen.sh downloaded, so it stays
    correct even if src/rnnoise_data.c was replaced by an export.
    """
    out = cache_dir / "pretrained"
    if (out / "rnnoise_data.c").is_file() and (out / "rnnoise_data.h").is_file():
        return out
    version_file = rnnoise_dir / "model_version"
    tarball = None
    if version_file.is_file():
        candidate = rnnoise_dir / f"rnnoise_data-{version_file.read_text().strip()}.tar.gz"
        if candidate.is_file():
            tarball = candidate
    if tarball is None:
        found = sorted(rnnoise_dir.glob("rnnoise_data-*.tar.gz"))
        tarball = found[-1] if found else None
    out.mkdir(parents=True, exist_ok=True)
    if tarball is not None:
        with tarfile.open(tarball, "r:gz") as tar:
            for name in ("rnnoise_data.c", "rnnoise_data.h"):
                member = tar.getmember(f"src/{name}")
                source = tar.extractfile(member)
                assert source is not None
                (out / name).write_bytes(source.read())
        return out
    backup = REPO_ROOT / "pretrained_backup"
    if (backup / "rnnoise_data.c").is_file() and (backup / "rnnoise_data.h").is_file():
        shutil.copy2(backup / "rnnoise_data.c", out / "rnnoise_data.c")
        shutil.copy2(backup / "rnnoise_data.h", out / "rnnoise_data.h")
        return out
    sys.exit(
        "Could not find the released weights. Expected rnnoise/rnnoise_data-<hash>.tar.gz "
        "(run ./autogen.sh in rnnoise/) or pretrained_backup/rnnoise_data.c and .h."
    )


def export_checkpoint(checkpoint: Path, rnnoise_dir: Path, out_dir: Path, quiet: bool = True) -> Path:
    """Run the upstream exporter: .pth -> rnnoise_data.c/.h (quantized)."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    script_dir = rnnoise_dir / "torch" / "rnnoise"
    # Newer PyTorch loads with weights_only=True in the upstream exporter, which
    # rejects extra metadata (optimizer state, numpy scalars). Hand it only the model.
    full = torch_load(checkpoint)
    slim = {"model_args": tuple(full.get("model_args", ())), "model_kwargs": dict(full.get("model_kwargs", {})),
            "state_dict": full["state_dict"]}
    with tempfile.TemporaryDirectory(prefix="rnnoise-export-") as tmp:
        slim_path = Path(tmp) / "model.pth"
        torch.save(slim, slim_path)
        result = subprocess.run(
            [sys.executable, "dump_rnnoise_weights.py", "--quantize", str(slim_path), str(out_dir.resolve())],
            cwd=script_dir, capture_output=True, text=True,
        )
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise RuntimeError(f"exporting {checkpoint} failed")
    if not quiet:
        print(result.stdout.strip())
    return out_dir


def checkpoint_c_dir(checkpoint: Path, rnnoise_dir: Path, cache_dir: Path) -> Path:
    key = sha256_file(checkpoint)[:16]
    out = cache_dir / "exports" / key
    if (out / "rnnoise_data.c").is_file() and (out / "rnnoise_data.h").is_file():
        return out
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    export_checkpoint(checkpoint, rnnoise_dir, tmp)
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out


# ---------------------------------------------------------------- denoiser build


def _compile(args: list[str]) -> None:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"compile failed: {' '.join(args)}\n{result.stderr[-3000:]}")


def build_denoiser(rnnoise_dir: Path, model_c_dir: Path, build_dir: Path, march_native: bool = True) -> Path:
    """Compile a standalone rnnoise_demo against the weights in model_c_dir."""
    if shutil.which("gcc") is None and shutil.which("cc") is None:
        sys.exit("No C compiler found. Install build-essential.")
    compiler = shutil.which("gcc") or shutil.which("cc")
    shutil.rmtree(build_dir, ignore_errors=True)
    (build_dir / "examples").mkdir(parents=True)
    shutil.copytree(rnnoise_dir / "src", build_dir / "src")
    shutil.copytree(rnnoise_dir / "include", build_dir / "include")
    shutil.copy2(rnnoise_dir / "examples" / "rnnoise_demo.c", build_dir / "examples" / "rnnoise_demo.c")
    for name in ("rnnoise_data.c", "rnnoise_data.h"):
        shutil.copy2(model_c_dir / name, build_dir / "src" / name)

    def flags(native: bool) -> list[str]:
        base = ["-O2", "-w", "-I", str(build_dir / "include"), "-I", str(build_dir / "src")]
        return base + (["-march=native"] if native else [])

    sources = [build_dir / "src" / name for name in LIB_SOURCES + ["rnnoise_data.c"]]
    sources.append(build_dir / "examples" / "rnnoise_demo.c")
    objects = [build_dir / (src.stem + ".o") for src in sources]

    def compile_all(native: bool) -> None:
        jobs = [[compiler, *flags(native), "-c", str(src), "-o", str(obj)] for src, obj in zip(sources, objects)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 4)) as pool:
            list(pool.map(_compile, jobs))

    try:
        compile_all(march_native)
    except RuntimeError:
        if not march_native:
            raise
        compile_all(False)
    binary = build_dir / "rnnoise_demo"
    _compile([compiler, *map(str, objects), "-lm", "-o", str(binary)])
    for obj in objects:
        obj.unlink(missing_ok=True)
    shutil.rmtree(build_dir / "src")
    shutil.rmtree(build_dir / "include")
    shutil.rmtree(build_dir / "examples")
    return binary


def denoiser_for_c_dir(model_c_dir: Path, rnnoise_dir: Path, cache_dir: Path) -> Path:
    digest = hashlib.sha256()
    for name in ("rnnoise_data.c", "rnnoise_data.h"):
        digest.update(sha256_file(model_c_dir / name).encode())
    for name in LIB_SOURCES + ["rnnoise_data.h"]:
        src = rnnoise_dir / "src" / name
        if src.is_file() and name != "rnnoise_data.h":
            digest.update(sha256_file(src).encode())
    key = digest.hexdigest()[:16]
    build_dir = cache_dir / "builds" / key
    binary = build_dir / "rnnoise_demo"
    if binary.is_file():
        return binary
    tmp = build_dir.with_name(build_dir.name + ".tmp")
    print(f"building denoiser for {model_c_dir} (about 10-30 s, cached afterwards)")
    start = time.time()
    build_denoiser(rnnoise_dir, model_c_dir, tmp)
    shutil.rmtree(build_dir, ignore_errors=True)
    tmp.rename(build_dir)
    print(f"built {binary} in {time.time() - start:.1f} s")
    return binary


def resolve_model(model: str, rnnoise_dir: Path, cache_dir: Path) -> tuple[Path, str]:
    """Return (denoiser binary, description) for `pretrained`, a .pth, or an export folder."""
    if model == "pretrained":
        c_dir = pretrained_c_dir(rnnoise_dir, cache_dir)
        return denoiser_for_c_dir(c_dir, rnnoise_dir, cache_dir), "pretrained (released rnnoise_data.c)"
    path = Path(model)
    if path.is_dir():
        if not (path / "rnnoise_data.c").is_file():
            sys.exit(f"{path} has no rnnoise_data.c. Pass 'pretrained', a .pth checkpoint, or an export folder.")
        return denoiser_for_c_dir(path, rnnoise_dir, cache_dir), f"exported weights {path}"
    if path.is_file() and path.suffix == ".pth":
        c_dir = checkpoint_c_dir(path, rnnoise_dir, cache_dir)
        return denoiser_for_c_dir(c_dir, rnnoise_dir, cache_dir), f"checkpoint {path}"
    sys.exit(f"--model must be 'pretrained', a .pth checkpoint, or a folder with rnnoise_data.c (got {model})")


# ---------------------------------------------------------------- inference


def denoise_array(binary: Path, audio_48k: np.ndarray) -> np.ndarray:
    """Run the demo binary on a 48 kHz float signal.

    The demo output lags its input by one frame (480 samples), so the input is
    padded with extra frames and the first frame of output is dropped. The
    result is sample-aligned with the input and has the same length.
    """
    length = len(audio_48k)
    frames = -(-length // FRAME_SIZE) + 2
    padded = np.zeros(frames * FRAME_SIZE)
    padded[:length] = audio_48k
    with tempfile.TemporaryDirectory(prefix="rnnoise-run-") as tmp:
        pcm_in = Path(tmp) / "in.pcm"
        pcm_out = Path(tmp) / "out.pcm"
        to_int16(padded).tofile(pcm_in)
        result = subprocess.run([str(binary), str(pcm_in), str(pcm_out)], capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"{binary} failed: {result.stderr.strip()}")
        out = np.fromfile(pcm_out, dtype=np.int16).astype(np.float64) / 32768.0
    out = out[FRAME_SIZE:]
    if len(out) < length:
        out = np.pad(out, (0, length - len(out)))
    return out[:length]
