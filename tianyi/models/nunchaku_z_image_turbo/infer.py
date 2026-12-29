"""Generate with Nunchaku Z-Image-Turbo INT4 R128 on an A100."""

from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, load_transformer=None, device="cuda"):
    if load_transformer is None:
        from nunchaku import NunchakuZImageTransformer2DModel

        load_transformer = NunchakuZImageTransformer2DModel.from_pretrained

    quant = hf_hub_download(**config["transformer"])
    transformer = load_transformer(quant, torch_dtype=torch.bfloat16)
    pipe = ZImagePipeline.from_pretrained(
        snapshot_download(**config["base"]),
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
        local_files_only=True,
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
