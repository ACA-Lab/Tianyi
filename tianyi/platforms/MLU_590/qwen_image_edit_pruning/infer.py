"""Edit an RGB reference with Qwen-Image-Edit-Pruning on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/qwen_image_edit_pruning/config.json"
)


@torch.no_grad()
def load_pipeline(config):
    from accelerate import hooks
    from diffusers import QwenImageEditPipeline

    set_precision()
    pipe = QwenImageEditPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    seen = set()
    for component in pipe.components.values():
        if not isinstance(component, torch.nn.Module):
            continue
        for tensor in (*component.parameters(), *component.buffers()):
            if id(tensor) not in seen:
                seen.add(id(tensor))
                # Keep the Parameters and release their file-backed CPU storage.
                tensor.data = tensor.detach().clone(memory_format=torch.preserve_format)

    move_tensor = hooks.set_module_tensor_to_device

    def move_without_cache_clear(*args, **kwargs):
        kwargs["clear_cache"] = False
        return move_tensor(*args, **kwargs)

    hooks.set_module_tensor_to_device = move_without_cache_clear
    pipe.enable_sequential_cpu_offload(device="mlu:0")
    return pipe


if __name__ == "__main__":
    sys.modules["transformer_engine"] = None
    from tianyi.models.qwen_edit_lora import edit_rgb

    run_cli(load_pipeline, edit_rgb, CONFIG, __doc__)
