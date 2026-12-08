#!/usr/bin/env python3
"""Download the public Xiph RNNoise training data (48 kHz speech, noise, RIRs).

These are the files the released RNNoise model was trained on:

  tts_speech_48k.sw        67.4 GB  clean speech, about 195 h, 58 OpenSLR corpora, many languages
  background_noise_v2.sw    1.3 GB  background noise, about 3.8 h
  contrib_noise.sw          1.0 GB  filtered user-contributed noise, about 2.9 h
  foreground_noise_v2.sw    0.4 GB  transient noise (keyboard, clicks, ...), about 1.1 h
  measured_rirs-v3.tar.gz    10 MB  72 measured room impulse responses (reverb)

The speech file is one long concatenation, ordered corpus by corpus. Instead of
downloading all of it, --speech-gb picks that many GB as regions spread evenly
over the whole file (HTTP range requests), so every corpus and language is
represented. The noise files are downloaded completely.

Each region is cut into --clip-seconds wav clips in its own folder:

  data/raw/xiph/speech/tts_r000/c0000.wav ...
  data/raw/xiph/noise/background_r000/... contrib_r000/...
  data/raw/xiph/fg_noise/foreground_r000/...
  data/raw/xiph/rirs/*.f32 and data/raw/xiph/rir_list.txt

build_dataset.py --split-by folder then keeps each region in one split, so
validation and test speech never comes from the same stretch of a recording as
training speech. Finished regions are skipped when the command is rerun.

    python3 scripts/download_xiph_dataset.py --root . --preset medium
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

BASE_URL = "https://media.xiph.org/rnnoise/data/"
RIR_ARCHIVE = "measured_rirs-v3.tar.gz"
SAMPLE_RATE = 48000
SAMPLE_WIDTH = 2
BYTES_PER_SECOND = SAMPLE_RATE * SAMPLE_WIDTH

# name -> (remote file, kind folder, region size in MB, take the whole file)
SOURCES = {
    "tts": ("tts_speech_48k.sw", "speech", 50, False),
    "background": ("background_noise_v2.sw", "noise", 50, True),
    "contrib": ("contrib_noise.sw", "noise", 50, True),
    "foreground": ("foreground_noise_v2.sw", "fg_noise", 50, True),
}
PRESETS = {"small": 5.0, "medium": 20.0, "large": 40.0, "full": 0.0}


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def plan_regions(size: int, region_bytes: int, want_bytes: int, whole: bool) -> list[tuple[int, int]]:
    """Return (offset, length) byte ranges, aligned to whole samples."""
    size -= size % SAMPLE_WIDTH
    region_bytes -= region_bytes % SAMPLE_WIDTH
    if whole or want_bytes <= 0 or want_bytes >= size:
        count = max(1, round(size / region_bytes))
        edges = [round(i * size / count / SAMPLE_WIDTH) * SAMPLE_WIDTH for i in range(count + 1)]
        return [(edges[i], edges[i + 1] - edges[i]) for i in range(count)]
    count = max(1, want_bytes // region_bytes)
    if count == 1:
        return [(0, region_bytes)]
    stride = (size - region_bytes) / (count - 1)
    return [(int(i * stride) // SAMPLE_WIDTH * SAMPLE_WIDTH, region_bytes) for i in range(count)]


def write_clip(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm)


def fetch_region(url: str, offset: int, length: int, out_dir: Path, clip_bytes: int, min_clip_bytes: int, retries: int = 4) -> int:
    done = out_dir / ".done"
    stamp = f"{url} {offset} {length} {clip_bytes}"
    if done.is_file():
        lines = done.read_text().splitlines()
        if len(lines) == 2 and lines[0] == stamp:
            return int(lines[1])
    for attempt in range(retries):
        tmp = out_dir.with_name(out_dir.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{offset + length - 1}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206 and offset > 0:
                    raise RuntimeError(f"server ignored the range request (HTTP {response.status})")
                clips = 0
                received = 0
                buffer = b""
                while received < length:
                    block = response.read(min(1 << 20, length - received))
                    if not block:
                        break
                    received += len(block)
                    buffer += block
                    while len(buffer) >= clip_bytes:
                        write_clip(tmp / f"c{clips:04d}.wav", buffer[:clip_bytes])
                        buffer = buffer[clip_bytes:]
                        clips += 1
                if received < length:
                    raise RuntimeError(f"got {received} of {length} bytes")
                buffer = buffer[: len(buffer) - len(buffer) % SAMPLE_WIDTH]
                if len(buffer) >= min_clip_bytes:
                    write_clip(tmp / f"c{clips:04d}.wav", buffer)
                    clips += 1
            shutil.rmtree(out_dir, ignore_errors=True)
            tmp.rename(out_dir)
            done.write_text(f"{stamp}\n{clips}\n")
            return clips
        except (urllib.error.URLError, OSError, RuntimeError) as error:
            shutil.rmtree(tmp, ignore_errors=True)
            if attempt == retries - 1:
                raise RuntimeError(f"{url} bytes {offset}+{length}: {error}") from error
            time.sleep(4 * 2 ** attempt)
    return 0


def fetch_rirs(dest: Path) -> list[Path]:
    rir_dir = dest / "rirs"
    files = sorted(rir_dir.glob("*.f32"))
    if not files:
        print(f"downloading {RIR_ARCHIVE}")
        with urllib.request.urlopen(BASE_URL + RIR_ARCHIVE, timeout=120) as response:
            data = response.read()
        rir_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for member in tar.getmembers():
                if member.isfile() and member.name.endswith(".f32"):
                    source = tar.extractfile(member)
                    assert source is not None
                    (rir_dir / Path(member.name).name).write_bytes(source.read())
        files = sorted(rir_dir.glob("*.f32"))
    (dest / "rir_list.txt").write_text("".join(f"{p.resolve()}\n" for p in files))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="the project folder ('.' when you are in it)")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="medium",
                        help="speech amount: small 5 GB (~14 h), medium 20 GB (~58 h), large 40 GB (~116 h), full 67 GB (~195 h)")
    parser.add_argument("--speech-gb", type=float, default=None, help="override the preset: GB of speech to download (0 = all)")
    parser.add_argument("--clip-seconds", type=float, default=20.0, help="length of each wav clip (default 20)")
    parser.add_argument("--speech-region-mb", type=int, default=SOURCES["tts"][2], help="contiguous MB per speech region (default 50, about 4.3 min)")
    parser.add_argument("--sources", default="tts,background,contrib,foreground",
                        help="comma list from tts,background,contrib,foreground (default all)")
    parser.add_argument("--no-rirs", action="store_true", help="skip the room impulse responses")
    parser.add_argument("--jobs", type=int, default=4, help="parallel downloads (default 4)")
    args = parser.parse_args()

    dest = (args.root / "data" / "raw" / "xiph").resolve()
    speech_gb = PRESETS[args.preset] if args.speech_gb is None else args.speech_gb
    clip_bytes = int(args.clip_seconds * SAMPLE_RATE) * SAMPLE_WIDTH
    names = [n.strip() for n in args.sources.split(",") if n.strip()]
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        sys.exit(f"unknown --sources {unknown}; choose from {', '.join(SOURCES)}")

    tasks = []
    plan = {}
    for name in names:
        remote, kind, region_mb, whole = SOURCES[name]
        if name == "tts":
            region_mb = args.speech_region_mb
        url = BASE_URL + remote
        size = remote_size(url)
        want = int(speech_gb * 1e9) if name == "tts" else 0
        regions = plan_regions(size, region_mb * 1_000_000, want, whole)
        total = sum(length for _, length in regions)
        plan[name] = {"url": url, "kind": kind, "remote_bytes": size, "regions": len(regions),
                      "bytes": total, "hours": round(total / BYTES_PER_SECOND / 3600, 2)}
        print(f"{name:10s} {remote:24s} {len(regions):4d} regions  {total / 1e9:6.2f} GB  {total / BYTES_PER_SECOND / 3600:6.1f} h -> {kind}/")
        wanted = {dest / kind / f"{name}_r{index:03d}" for index in range(len(regions))}
        for stale in (dest / kind).glob(f"{name}_r*"):
            if stale not in wanted:
                shutil.rmtree(stale)
        for index, (offset, length) in enumerate(regions):
            tasks.append((name, url, offset, length, dest / kind / f"{name}_r{index:03d}"))

    needed = sum(p["bytes"] for p in plan.values())
    free = shutil.disk_usage(dest.parent if dest.parent.exists() else args.root).free
    print(f"total {needed / 1e9:.1f} GB to {dest} (free disk: {free / 1e9:.0f} GB)")
    if needed > free:
        sys.exit("not enough free disk space. Lower --speech-gb or free space.")

    start = time.time()
    clips = {name: 0 for name in names}
    finished = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {
            pool.submit(fetch_region, url, offset, length, out_dir, clip_bytes, SAMPLE_RATE * SAMPLE_WIDTH): name
            for name, url, offset, length, out_dir in tasks
        }
        for future in concurrent.futures.as_completed(futures):
            clips[futures[future]] += future.result()
            finished += 1
            if finished % max(1, len(tasks) // 20) == 0 or finished == len(tasks):
                print(f"  {finished}/{len(tasks)} regions done ({time.time() - start:.0f} s)", flush=True)
    for name in names:
        plan[name]["clips"] = clips[name]

    rirs = [] if args.no_rirs else fetch_rirs(dest)
    summary = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "clip_seconds": args.clip_seconds,
               "speech_gb": speech_gb, "sources": plan, "rirs": len(rirs)}
    (dest / "download.json").write_text(json.dumps(summary, indent=2) + "\n")

    print()
    for kind in ("speech", "noise", "fg_noise"):
        hours = sum(p["hours"] for p in plan.values() if p["kind"] == kind)
        count = sum(p["clips"] for p in plan.values() if p["kind"] == kind)
        if count:
            print(f"{kind:9s} {count:6d} clips  {hours:6.1f} h  -> {dest / kind}")
    if rirs:
        print(f"rirs      {len(rirs):6d} files          -> {dest / 'rir_list.txt'}")
    print("Next: python3 scripts/build_dataset.py --split-by folder ... (see README, section 7.5).")


if __name__ == "__main__":
    main()
