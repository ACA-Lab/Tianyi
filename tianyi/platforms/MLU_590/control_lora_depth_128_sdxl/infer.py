"""Run the SDXL rank-128 depth Control-LoRA on MLU590."""

import torch

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def main():
    prepare_runtime()
    from evaluation.geneval.prepare_midas import cached_depth
    from tianyi.models.control_lora_depth_128_sdxl.infer import run

    run(
        __doc__,
        depth_factory=cached_depth,
        empty_cache=torch.mlu.empty_cache,
        server_module=f"{__package__}.server",
    )


if __name__ == "__main__":
    main()
