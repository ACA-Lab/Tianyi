"""Run four-step LightX2V Wan2.1 distillation on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.lightx2v_wan21_cfg_distill.infer import main

if __name__ == "__main__":
    # Each LightX2V subprocess imports this model's SDPA implementation.
    os.environ["PYTHONPATH"] = f"{Path(__file__).parent}:{os.environ['PYTHONPATH']}"
    main()
