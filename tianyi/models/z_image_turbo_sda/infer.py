"""Generate with the Z-Image-Turbo SDA full-factor LoKr checkpoint."""

from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open

from tianyi.models.text_to_image import run_cli


@torch.no_grad()
def merge_lokr(transformer, weight):
    parameters = dict(transformer.named_parameters())
    with safe_open(weight, framework="pt", device="cpu") as state:
        for key in sorted(state.keys()):
            if key.endswith(".lokr_w1"):
                prefix = key.removesuffix(".lokr_w1")
                name = prefix.removeprefix("diffusion_model.") + ".weight"
                parameter = parameters[name]
                left = state.get_tensor(key).to(parameter.device, torch.float32)
                right = state.get_tensor(prefix + ".lokr_w2").to(
                    parameter.device, torch.float32
                )
                update = torch.kron(left, right).reshape(parameter.shape)
                parameter.add_(update.to(parameter.dtype))


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = ZImagePipeline.from_pretrained(
        snapshot_download(**config["base"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    merge_lokr(pipe.transformer, hf_hub_download(**config["adapter"]))
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
