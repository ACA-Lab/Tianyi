"""Run Sat3DGen's official aligned DSM metric on the Seattle fixture."""

import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from DSM_processing.calculate_DSM_metric2 import single_evaluation_run


def main():
    output = Path("/outputs")
    random.seed(42)
    np.random.seed(42)
    # A reference aligned to an earlier prediction must not be reused.
    with TemporaryDirectory() as cache:
        result = single_evaluation_run(
            str(output / "generated/prediction.npz"),
            str(output / "fixture/dsm.npz"),
            str(output),
            cache,
            visualize=False,
            spatial_align=True,
        )
    if result is None:
        raise RuntimeError("Sat3DGen DSM alignment failed")
    errors, rmse, mae = result
    if not len(errors) or not np.isfinite([mae, rmse]).all():
        raise ValueError("Sat3DGen did not produce finite DSM metrics")
    metrics = {"mae_m": float(mae), "rmse_m": float(rmse), "valid_pixels": len(errors)}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
