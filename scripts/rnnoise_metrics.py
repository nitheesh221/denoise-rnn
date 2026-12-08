"""Speech-enhancement metrics used for validation, testing, and inference.

All metrics are computed at 16 kHz. Every metric is higher-is-better.
Reference metrics need the clean signal that was mixed into the noisy input.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly, stft

METRIC_RATE = 16000


@dataclass(frozen=True)
class MetricInfo:
    name: str
    needs_reference: bool
    unit: str
    typical_range: str
    description: str


METRICS: dict[str, MetricInfo] = {
    "pesq": MetricInfo("pesq", True, "MOS-LQO", "1.0 to 4.5", "ITU-T P.862.2 wideband perceived speech quality"),
    "stoi": MetricInfo("stoi", True, "", "0 to 1", "short-time objective intelligibility"),
    "si_sdr": MetricInfo("si_sdr", True, "dB", "about -20 to 30", "scale-invariant signal-to-distortion ratio"),
    "fwsegsnr": MetricInfo("fwsegsnr", True, "dB", "-10 to 35", "frequency-weighted segmental SNR"),
    "dnsmos": MetricInfo("dnsmos", False, "MOS", "1 to 5", "DNSMOS P.835 SIG, BAK, OVRL (no clean reference)"),
}

# Column names produced by each metric.
METRIC_COLUMNS: dict[str, list[str]] = {
    "pesq": ["pesq"],
    "stoi": ["stoi"],
    "si_sdr": ["si_sdr"],
    "fwsegsnr": ["fwsegsnr"],
    "dnsmos": ["dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"],
}


def parse_metric_list(text: str | None) -> list[str]:
    if text is None:
        return []
    text = text.strip().lower()
    if text in ("", "none", "off", "no"):
        return []
    if text == "all":
        return list(METRICS)
    names = [part.strip().replace("-", "_") for part in text.split(",") if part.strip()]
    aliases = {"sisdr": "si_sdr", "fwseg_snr": "fwsegsnr", "fw_seg_snr": "fwsegsnr"}
    names = [aliases.get(name, name) for name in names]
    unknown = [name for name in names if name not in METRICS]
    if unknown:
        raise ValueError(f"unknown metric(s) {unknown}. Choose from {list(METRICS)}, 'all', or 'none'.")
    return list(dict.fromkeys(names))


def resample(audio: np.ndarray, source_rate: int, target_rate: int = METRIC_RATE) -> np.ndarray:
    if source_rate == target_rate:
        return audio
    divisor = gcd(source_rate, target_rate)
    return resample_poly(audio, target_rate // divisor, source_rate // divisor)


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    reference = reference - np.mean(reference)
    estimate = estimate - np.mean(estimate)
    energy = float(np.dot(reference, reference))
    if energy < 1e-12:
        return float("nan")
    target = (float(np.dot(reference, estimate)) / energy) * reference
    error = estimate - target
    return float(10.0 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(error, error) + 1e-12)))


_CENT_FREQ = np.array([
    50.0000, 120.000, 190.000, 260.000, 330.000, 400.000, 470.000, 540.000, 617.372, 703.378,
    798.717, 904.128, 1020.38, 1148.30, 1288.72, 1442.54, 1610.70, 1794.16, 1993.93, 2211.08,
    2446.71, 2701.97, 2978.04, 3276.17, 3597.63,
])
_BANDWIDTH = np.array([
    70.0000, 70.0000, 70.0000, 70.0000, 70.0000, 70.0000, 70.0000, 77.3724, 86.0056, 95.3398,
    105.411, 116.256, 127.914, 140.423, 153.823, 168.154, 183.457, 199.776, 217.153, 235.631,
    255.255, 276.072, 298.126, 321.465, 346.136,
])


def fw_seg_snr(clean: np.ndarray, enhanced: np.ndarray, sample_rate: int = METRIC_RATE) -> float:
    """Frequency-weighted segmental SNR (Loizou / pysepm formulation)."""
    eps = np.finfo(np.float64).eps
    clean = clean.astype(np.float64) + eps
    enhanced = enhanced.astype(np.float64) + eps
    winlength = int(round(0.03 * sample_rate))
    skiprate = int(np.floor(0.25 * 0.03 * sample_rate))
    n_fft = int(2 ** np.ceil(np.log2(2 * winlength)))
    n_half = n_fft // 2
    max_freq = sample_rate / 2.0
    min_factor = np.exp(-30.0 / (2.0 * 2.303))
    crit = np.zeros((len(_CENT_FREQ), n_half))
    bins = np.arange(n_half)
    for index, (f_c, bw_hz) in enumerate(zip(_CENT_FREQ, _BANDWIDTH)):
        f0 = (f_c / max_freq) * n_half
        bw = (bw_hz / max_freq) * n_half
        weights = np.exp(-11.0 * (((bins - np.floor(f0)) / bw) ** 2) + np.log(_BANDWIDTH[0]) - np.log(bw_hz))
        crit[index] = weights * (weights > min_factor)
    window = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(1, winlength + 1) / (winlength + 1)))
    num_frames = len(clean) / skiprate - (winlength / skiprate)
    used = int(num_frames) * skiprate + int(winlength - skiprate)
    if num_frames < 1 or used < winlength:
        return float("nan")

    def spectrum(signal: np.ndarray) -> np.ndarray:
        _, _, transform = stft(
            signal[:used], fs=sample_rate, window=window, nperseg=winlength, noverlap=winlength - skiprate,
            nfft=n_fft, detrend=False, return_onesided=True, boundary=None, padded=False,
        )
        magnitude = np.abs(transform)[:-1, :]
        return magnitude / (magnitude.sum(axis=0, keepdims=True) + eps)

    clean_energy = crit.dot(spectrum(clean))
    processed = crit.dot(spectrum(enhanced))
    error = (clean_energy - processed) ** 2
    error[error < eps] = eps
    weight = clean_energy ** 0.2
    snr = 10.0 * np.log10((clean_energy ** 2) / error)
    frame_scores = np.sum(weight * snr, axis=0) / (np.sum(weight, axis=0) + eps)
    return float(np.mean(np.clip(frame_scores, -10.0, 35.0)))


def pesq_wb(clean: np.ndarray, enhanced: np.ndarray) -> float:
    from pesq import pesq

    try:
        return float(pesq(METRIC_RATE, clean, enhanced, "wb"))
    except Exception:
        return float("nan")


def stoi(clean: np.ndarray, enhanced: np.ndarray) -> float:
    from pystoi import stoi as stoi_fn

    return float(stoi_fn(clean, enhanced, METRIC_RATE, extended=False))


class Dnsmos:
    """DNSMOS P.835 (Microsoft DNS Challenge), non-personalized polynomials."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        if not Path(onnx_path).is_file():
            raise FileNotFoundError(
                f"DNSMOS model not found at {onnx_path}. Download sig_bak_ovr.onnx (see README, DNSMOS)."
            )
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
        self.p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
        self.p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])

    def __call__(self, audio_16k: np.ndarray) -> dict[str, float]:
        segment = int(9.01 * METRIC_RATE)
        audio = np.asarray(audio_16k, dtype=np.float32)
        if len(audio) == 0:
            return {"dnsmos_sig": float("nan"), "dnsmos_bak": float("nan"), "dnsmos_ovrl": float("nan")}
        while len(audio) < segment:
            audio = np.concatenate([audio, audio])
        hops = max(int(np.floor(len(audio) / METRIC_RATE) - 9.01) + 1, 1)
        sig, bak, ovr = [], [], []
        for index in range(hops):
            clip = audio[index * METRIC_RATE : index * METRIC_RATE + segment]
            if len(clip) < segment:
                clip = np.pad(clip, (0, segment - len(clip)))
            raw_sig, raw_bak, raw_ovr = self.session.run(None, {self.input_name: clip[np.newaxis, :]})[0][0]
            sig.append(float(self.p_sig(raw_sig)))
            bak.append(float(self.p_bak(raw_bak)))
            ovr.append(float(self.p_ovr(raw_ovr)))
        return {"dnsmos_sig": float(np.mean(sig)), "dnsmos_bak": float(np.mean(bak)), "dnsmos_ovrl": float(np.mean(ovr))}


def score(
    metrics: list[str],
    enhanced: np.ndarray,
    sample_rate: int,
    clean: np.ndarray | None = None,
    dnsmos: Dnsmos | None = None,
) -> dict[str, float]:
    """Compute the requested metrics. Reference metrics are skipped when clean is None."""
    enhanced_16 = resample(enhanced, sample_rate)
    clean_16 = None
    if clean is not None:
        clean_16 = resample(clean, sample_rate)
        length = min(len(clean_16), len(enhanced_16))
        clean_16 = clean_16[:length]
        enhanced_16 = enhanced_16[:length]
    out: dict[str, float] = {}
    for name in metrics:
        info = METRICS[name]
        if info.needs_reference and clean_16 is None:
            continue
        if name == "pesq":
            out["pesq"] = pesq_wb(clean_16, enhanced_16)
        elif name == "stoi":
            out["stoi"] = stoi(clean_16, enhanced_16)
        elif name == "si_sdr":
            out["si_sdr"] = si_sdr(clean_16, enhanced_16)
        elif name == "fwsegsnr":
            out["fwsegsnr"] = fw_seg_snr(clean_16, enhanced_16)
        elif name == "dnsmos":
            if dnsmos is None:
                raise ValueError("dnsmos requested but no DNSMOS model was loaded")
            out.update(dnsmos(enhanced_16))
    return out


def mean_scores(rows: list[dict[str, float]], columns: list[str]) -> dict[str, float]:
    result = {}
    for column in columns:
        values = [row[column] for row in rows if column in row and row[column] == row[column]]
        result[column] = float(np.mean(values)) if values else float("nan")
    return result
