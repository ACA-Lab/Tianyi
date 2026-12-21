"""Generate a short tsunami clip with Wan2.1 on two MetaX C500 cards."""

import os
from pathlib import Path

from tianyi.models.remade_wan_t2v import run_adapter

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/remade_tsunami"

if __name__ == "__main__":
    os.environ["NCCL_IB_DISABLE"] = "1"
    run_adapter(MODEL_DIR, __doc__)
