"""Generate images with Boogu Image 0.1 Turbo on MetaX C500."""

import os
from functools import partial
from pathlib import Path

import torch


def swiglu(x, y):
    gate = x.float()
    return (gate * y.float() / (1 + torch.exp(-gate))).to(x.dtype)


def main():
    # Boogu selects the accelerator RMSNorm and attention implementations at import.
    os.environ["device"] = "cuda:0"
    from boogu.models.transformers import block_lumina2

    from tianyi.models.boogu_image_01_turbo import infer

    block_lumina2.swiglu = swiglu
    load_pipeline = partial(
        infer.load_pipeline,
        pipeline_class=infer.BooguImageTurboPipeline,
        prompt_list=True,
    )
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
