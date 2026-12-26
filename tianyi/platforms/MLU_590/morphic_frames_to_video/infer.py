"""Run Morphic's Wan2.2 interpolation adapter on four MLU590 cards."""

import os
import sys


def main():
    rank = int(os.environ["LOCAL_RANK"])
    os.environ["MLU_VISIBLE_DEVICES"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"

    # Use PEFT's standard linear layers on the high-noise expert.
    sys.modules["transformer_engine"] = None
    import torch
    import torch_mlu  # noqa: F401

    from tianyi.models.morphic_frames_to_video import infer
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    infer.main(backend=torch.mlu)


if __name__ == "__main__":
    main()
