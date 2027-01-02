"""Generate images from pose maps with the SDXL T2I Adapter on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.t2i_adapter_openpose_sdxl import infer
from tianyi.platforms.MUXI_C500._sdxl_projections import use_short_projections


def load_adapter(config):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipe = infer.load_adapter(config)
    use_short_projections(pipe)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_adapter,
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
