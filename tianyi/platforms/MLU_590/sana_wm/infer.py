"""Generate video with SANA-WM Bidirectional on MLU590."""

import sys
import warnings
from pathlib import Path


def main():
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None
    warnings.filterwarnings("error", message=r".*fall back to run on the CPU.*")
    warnings.filterwarnings("error", message=r".*MLUFallback\.cpp.*")

    import torch

    from tianyi.models.sana_wm.infer import run
    from tianyi.platforms.MLU_590.precision import set_precision
    from tianyi.platforms.MLU_590.sana_wm.compat import install

    torch.set_num_threads(8)
    set_precision()
    install()
    run(device="mlu:0", camera=Path("/opt/tianyi/sana-wm/asset/sana_wm"))


if __name__ == "__main__":
    main()
