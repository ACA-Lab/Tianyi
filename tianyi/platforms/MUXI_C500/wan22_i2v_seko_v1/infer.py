"""Generate Wan2.2 Seko V1 videos on MetaX C500."""

import os
from pathlib import Path

import torch

CONFIG = Path(__file__).resolve().parents[3] / "models/wan22_i2v_seko_v1/config.json"


def main():
    os.environ.update(PLATFORM="metax_cuda", DTYPE="BF16", SENSITIVE_LAYER_DTYPE="None")
    from tianyi.models.wan_distilled_lightx2v import generate
    from tianyi.platforms.MUXI_C500.wan21_lightx2v_i2v_14b.attention import install

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    install()
    generate(CONFIG)


if __name__ == "__main__":
    main()
