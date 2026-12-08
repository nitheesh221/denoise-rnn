#!/usr/bin/env python3
"""Score one denoised file against its clean reference (and optionally the noisy input).

    python3 scripts/evaluate.py --self-test
    python3 scripts/evaluate.py --clean clean.wav --noisy noisy.wav --enhanced denoised.wav --metrics all
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rnnoise_metrics as rm  # noqa: E402
import rnnoise_tools as rt  # noqa: E402


def self_test() -> None:
    rate = rm.METRIC_RATE
    t = np.arange(3 * rate) / rate
    clean = 0.4 * np.sin(2 * np.pi * 180 * t) + 0.2 * np.sin(2 * np.pi * 360 * t) + 0.1 * np.sin(2 * np.pi * 720 * t)
    noise = 0.2 * np.random.default_rng(0).standard_normal(len(clean))
    noisy = clean + noise
    enhanced = clean + 0.05 * noise
    names = ["pesq", "stoi", "si_sdr", "fwsegsnr"]
    good = rm.score(names, enhanced, rate, clean)
    bad = rm.score(names, noisy, rate, clean)
    for name in names:
        if not good[name] > bad[name]:
            raise SystemExit(f"self-test failed for {name}: enhanced {good[name]} noisy {bad[name]}")
        print(f"  {name:9s} noisy {bad[name]:8.3f}  enhanced {good[name]:8.3f}")
    print("self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--clean", type=Path)
    parser.add_argument("--enhanced", type=Path)
    parser.add_argument("--noisy", type=Path)
    parser.add_argument("--metrics", default="pesq,stoi,si_sdr,fwsegsnr", help="none, all, or a list")
    parser.add_argument("--dnsmos-onnx", type=Path, default=rt.default_dnsmos_path())
    parser.add_argument("--compensate-ms", type=float, default=0.0, help="drop this much from the start of clean/noisy. Keep 0 for files written by infer.py, which are already aligned")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.enhanced is None:
        parser.error("--enhanced is required unless --self-test is set")
    metrics = rm.parse_metric_list(args.metrics)
    dnsmos = rm.Dnsmos(args.dnsmos_onnx) if "dnsmos" in metrics else None
    enhanced = rt.load_audio(args.enhanced)
    delay = int(round(args.compensate_ms * rt.SAMPLE_RATE / 1000.0))
    clean = rt.load_audio(args.clean)[delay:] if args.clean else None
    noisy = rt.load_audio(args.noisy)[delay:] if args.noisy else None
    result = {"enhanced": str(args.enhanced), "clean": str(args.clean or ""), "noisy": str(args.noisy or "")}
    result["scores"] = rm.score(metrics, enhanced, rt.SAMPLE_RATE, clean, dnsmos)
    if noisy is not None:
        result["scores_noisy"] = rm.score(metrics, noisy, rt.SAMPLE_RATE, clean, dnsmos)
        if "si_sdr" in result["scores"] and "si_sdr" in result["scores_noisy"]:
            result["si_sdri"] = result["scores"]["si_sdr"] - result["scores_noisy"]["si_sdr"]
    print(f"{'metric':12s} {'enhanced':>10s} {'noisy':>10s}")
    for key, value in result["scores"].items():
        base = result.get("scores_noisy", {}).get(key, float("nan"))
        print(f"{key:12s} {value:10.4f} {base:10.4f}" if math.isfinite(base) else f"{key:12s} {value:10.4f}")
    if "si_sdri" in result:
        print(f"{'si_sdri':12s} {result['si_sdri']:10.4f}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
