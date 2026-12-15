"""Animate an image with CogVideoX1.5-5B on MetaX C500."""

import os
from functools import partial
from pathlib import Path


def main():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import transformers
    from diffusers.utils import import_utils

    # Only the CogVideoX transformer uses the MACA FlashAttention kernel.
    torch.set_num_threads(6)
    import_utils._flash_attn_available = False
    transformers.utils.import_utils.is_flash_attn_2_available = lambda: False
    transformers.utils.is_flash_attn_2_available = lambda: False

    from tianyi.models.zai_cogvideox_15_5b_i2v import infer

    infer.run_cli(
        partial(
            infer.load_pipeline, pipeline_class=infer.CogVideoXImageToVideoPipeline
        ),
        Path(infer.__file__).with_name("config.json"),
        image_conditioned=True,
    )


if __name__ == "__main__":
    main()
