"""Generate images with Qwen-Image on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/qwen_image/config.json"


def apply_rotary(hidden_states, frequencies):
    states = hidden_states.float().unflatten(-1, (-1, 2))
    real, imag = states.unbind(-1)
    cos, sin = frequencies.unsqueeze(1).unbind(-1)
    return (
        torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
        .flatten(3)
        .to(hidden_states.dtype)
    )


def install_rotary(embedder):
    from diffusers.models.transformers import transformer_qwenimage

    original = embedder.forward

    def forward(video_fhw, device=None, max_txt_seq_len=None):
        values = original(
            video_fhw, device=torch.device("cpu"), max_txt_seq_len=max_txt_seq_len
        )
        return tuple(
            torch.view_as_real(value).contiguous().to(device or "cpu")
            for value in values
        )

    embedder.forward = forward
    transformer_qwenimage.ROPE_PER_DEVICE["mlu"] = apply_rotary


def load_pipeline(config, *, num_threads=8):
    sys.modules.setdefault("transformer_engine", None)

    import accelerate.hooks
    from diffusers import DiffusionPipeline
    from huggingface_hub import snapshot_download

    torch.mlu.set_device(0)
    torch.set_num_threads(num_threads)
    set_precision()
    source = snapshot_download(**config["checkpoint"])
    pipe = DiffusionPipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True
    )

    install_rotary(pipe.transformer.pos_embed)

    # Each offload hook reads from RAM instead of the checkpoint's file mapping.
    with torch.no_grad():
        for component in (pipe.text_encoder, pipe.transformer, pipe.vae):
            for parameter in component.parameters():
                parameter.data = parameter.detach().clone()

    accelerate.hooks.set_module_tensor_to_device = partial(
        accelerate.hooks.set_module_tensor_to_device, clear_cache=False
    )
    pipe.enable_sequential_cpu_offload(gpu_id=0, device="mlu")
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
