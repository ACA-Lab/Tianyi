"""Run the original SRPO graph with BF16 copies of its FP8 weights."""

from pathlib import Path

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run

CHECKPOINT = "Flux1-Dev-SRPO-v1-fp8.safetensors"


def prepare():
    import comfy.sd as sd

    torch.set_num_threads(8)
    original = sd.load_diffusion_model

    def load(path, model_options=None, disable_dynamic=False):
        options = dict(model_options or {})
        if Path(path).name != CHECKPOINT:
            return original(
                path, model_options=options, disable_dynamic=disable_dynamic
            )

        options["offload_device"] = torch.device("cpu")
        patcher = original(path, model_options=options, disable_dynamic=True)
        # E4M3 values convert exactly to the graph's BF16 compute dtype.
        for parameter in patcher.model.diffusion_model.parameters():
            parameter.data = parameter.data.to(torch.bfloat16)
        return patcher

    sd.load_diffusion_model = load


if __name__ == "__main__":
    run(prepare)
