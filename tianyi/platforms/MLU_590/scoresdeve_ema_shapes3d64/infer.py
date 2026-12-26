"""Generate ScoreSDE VE Shapes3D samples on MLU590."""

import warnings

import torch_mlu  # noqa: F401

from tianyi.models.scoresdeve_ema_shapes3d64.infer import main

if __name__ == "__main__":
    warnings.filterwarnings(
        "error", message=r".*(MLUFallback\.cpp|fall back to run on the CPU).*"
    )
    main("mlu:0")
