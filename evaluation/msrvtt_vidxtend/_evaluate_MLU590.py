"""Use the MLU590 pipeline inside the shared VidXTend evaluation."""

import sys

if __name__ == "__main__":
    sys.modules["transformer_engine"] = None

    import torch

    from evaluation.msrvtt_vidxtend.evaluate import main
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    torch.set_num_threads(8)
    main(device="mlu")
