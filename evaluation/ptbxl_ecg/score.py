"""Compute FID and polynomial KID on the archived ECG waveform features."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.linalg import sqrtm
from scipy.signal import welch

from evaluation.ptbxl_ecg.evaluate import COUNT

SOURCE = "https://physionet.org/files/ptb-xl/1.0.3/"
MANIFEST = Path(__file__).with_name("records.jsonl")
LEAD_INDICES = [0, 1, 6, 7, 8, 9, 10, 11]
BANDS = [(0.5, 5), (5, 15), (15, 40), (40, 100), (100, 200)]
LAGS = (1, 2, 5, 10, 25, 50, 100, 250)


def fetch_record(row, directory):
    stem = directory / row["record"]
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("hea", "dat"):
        path = stem.with_suffix(f".{suffix}")
        if not path.exists():
            with urlopen(f"{SOURCE}{row['record']}.{suffix}", timeout=60) as response:
                body = response.read()
            if hashlib.sha256(body).hexdigest() != row[suffix]:
                raise ValueError(f"PTB-XL record differs from the archive: {path.name}")
            path.write_bytes(body)
    return read_record(stem)


def read_record(stem):
    lines = stem.with_suffix(".hea").read_text().splitlines()
    _, channels, rate, points, *_ = lines[0].split()
    if (int(channels), int(rate), int(points)) != (12, 500, 5000):
        raise ValueError(f"Unexpected WFDB header for {stem.name}")
    gains, baselines = [], []
    for channel in lines[1:13]:
        _, encoding, calibration, *_ = channel.split()
        match = re.fullmatch(r"([0-9.]+)\(([-0-9.]+)\)/mV", calibration)
        if encoding != "16" or match is None:
            raise ValueError(f"Unexpected WFDB calibration for {stem.name}")
        gain, baseline = map(float, match.groups())
        gains.append(gain)
        baselines.append(baseline)
    raw = np.fromfile(stem.with_suffix(".dat"), dtype="<i2").reshape(5000, 12)
    millivolts = (raw.astype(np.float64) - baselines) / gains
    return millivolts[:, LEAD_INDICES] * 1000


def features(signal):
    row = []
    for lead in signal.T.astype(np.float64):
        q = np.quantile(lead, [0.05, 0.25, 0.5, 0.75, 0.95])
        centered = lead - lead.mean()
        row.extend(
            [
                lead.mean(),
                lead.std(),
                np.mean(np.abs(lead)),
                np.sqrt(np.mean(lead * lead)),
                *q,
                q[3] - q[1],
                np.ptp(lead),
                np.mean(np.diff(lead) ** 2) ** 0.5,
                np.mean(np.signbit(lead[1:]) != np.signbit(lead[:-1])),
            ]
        )
        frequency, density = welch(lead, fs=500, nperseg=1024, noverlap=512)
        power = np.trapz(density, frequency) + 1e-12
        for low, high in BANDS:
            band = (frequency >= low) & (frequency < high)
            row.append(np.trapz(density[band], frequency[band]) / power)
        denominator = centered @ centered + 1e-12
        row.extend(centered[:-lag] @ centered[lag:] / denominator for lag in LAGS)
    row.extend(np.corrcoef(signal.T)[np.triu_indices(8, 1)])
    return np.asarray(row)


def fid(generated, reference):
    difference = generated.mean(0) - reference.mean(0)
    ridge = 1e-6 * np.eye(generated.shape[1])
    first = np.cov(generated, rowvar=False) + ridge
    second = np.cov(reference, rowvar=False) + ridge
    root = sqrtm(first @ second).real
    return float(difference @ difference + np.trace(first + second - 2 * root))


def kid(generated, reference):
    dim = generated.shape[1]
    first = (generated @ generated.T / dim + 1) ** 3
    second = (reference @ reference.T / dim + 1) ** 3
    cross = (generated @ reference.T / dim + 1) ** 3
    np.fill_diagonal(first, 0)
    np.fill_diagonal(second, 0)
    return float(
        (first.sum() + second.sum()) / (COUNT * (COUNT - 1)) - 2 * cross.mean()
    )


def score(generated, reference):
    generated = np.stack([features(signal) for signal in generated])
    reference = np.stack([features(signal) for signal in reference])
    pooled = np.concatenate([generated, reference])
    center, scale = pooled.mean(0), pooled.std(0)
    scale[scale < 1e-8] = 1
    gen, ref = (generated - center) / scale, (reference - center) / scale
    rng = np.random.default_rng(20261111)
    bootstrap = [
        kid(gen[rng.integers(0, COUNT, COUNT)], ref[rng.integers(0, COUNT, COUNT)])
        for _ in range(1000)
    ]
    return {
        "sample_count": COUNT,
        "fid": fid(gen, ref),
        "kid_unbiased_polynomial_degree3": kid(gen, ref),
        "kid_bootstrap_mean": float(np.mean(bootstrap)),
        "kid_bootstrap_std": float(np.std(bootstrap, ddof=1)),
    }


def main():
    root = Path("/outputs")
    generated = np.stack(
        [np.load(root / "generated" / f"{index:04d}.npy") for index in range(COUNT)]
    )
    if generated.shape != (COUNT, 5000, 8):
        raise ValueError(f"Unexpected generated ECG shape: {generated.shape}")
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    with ThreadPoolExecutor(max_workers=6) as pool:
        reference = np.stack(
            list(pool.map(lambda row: fetch_record(row, root / "ptbxl"), rows))
        )
    result = score(generated, reference)
    (root / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
