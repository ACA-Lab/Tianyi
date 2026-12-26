"""Download the Seattle input pair and compute the official aligned DSM metric."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

OUTPUT = Path("/outputs")
TILE = "satellite_47.55863314490528_-122.28787035570775"
SATELLITE = (
    "https://huggingface.co/datasets/An-Xiao/MIG-RS-Bench/resolve/"
    "facee528779ec708a64439a8e7088d7863f0012c/images/VIGOR/Seattle/satellite/"
)
DSM = (
    "https://huggingface.co/datasets/qian43/VIGOR_SAT3DGEN_add_skymask_DSM_satdepth/resolve/"
    "37d4ddf300eee77d5d8e54ca3cf1bdfc2dcee744/Seattle_DSM.zip"
)


def save_asset(filename, data, expected):
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {filename}")
    (OUTPUT / filename).write_bytes(data)


def prepare():
    import requests
    from remotezip import RemoteZip

    with requests.get(f"{SATELLITE}{TILE}.png", timeout=60) as response:
        response.raise_for_status()
        save_asset(
            "satellite.png",
            response.content,
            "187ec5c4627259b89742f8b472660bf0350f19819949319ed18bbeddf1e2c57b",
        )
    with RemoteZip(DSM, timeout=60) as archive:
        save_asset(
            "dsm.npz",
            archive.read(f"Seattle_DSM/{TILE}_dsm.npz"),
            "b402d46a415c3eadef2e2d4578d3a76a482303db9d4ec681a6fb90c2a655525f",
        )


def score():
    import numpy as np
    from DSM_processing.calculate_DSM_metric2 import single_evaluation_run

    np.random.seed(42)
    with TemporaryDirectory(prefix="sat3dgen-align-") as cache:
        result = single_evaluation_run(
            str(OUTPUT / "prediction.npz"),
            str(OUTPUT / "dsm.npz"),
            str(OUTPUT),
            cache,
            visualize=False,
            spatial_align=True,
        )
    if result is None:
        raise RuntimeError("Could not align the predicted and reference DSMs")
    errors, rmse, mae = result
    metrics = {"mae_m": float(mae), "rmse_m": float(rmse), "valid_pixels": len(errors)}
    (OUTPUT / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print(f"Aligned DSM MAE {mae:.6f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    {"prepare": prepare, "score": score}[parser.parse_args().stage]()
