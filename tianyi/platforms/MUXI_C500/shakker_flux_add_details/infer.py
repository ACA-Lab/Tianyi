"""Generate images with the Shakker FLUX Add Details LoRA on MetaX C500."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.diffusion_lora import _load_base
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe, _ = _load_base(config)
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipe.fuse_lora(lora_scale=config["lora_scale"])
    return pipe.to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
