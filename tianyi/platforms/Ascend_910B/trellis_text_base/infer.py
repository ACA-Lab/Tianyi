"""Generate a mesh with TRELLIS Text Base on Ascend 910B."""

from pathlib import Path

import torch

from tianyi.models.trellis_text import main

CONFIG = Path(__file__).resolve().parents[3] / "models/trellis_text_base/config.json"

if __name__ == "__main__":
    torch.npu.set_device(0)
    main(CONFIG, device="npu")
