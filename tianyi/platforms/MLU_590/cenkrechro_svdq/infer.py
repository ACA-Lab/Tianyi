"""Generate FLUX images with the INT4 CenKreChro V2.3 transformer."""

import json
import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from accelerate import cpu_offload
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

from .ops import prepare_weights

MODELS = Path(__file__).resolve().parents[3] / "models"
DEVICE = torch.device("mlu:0")


def offload_blocks(transformer):
    for name, child in transformer.named_children():
        if name not in ("transformer_blocks", "single_transformer_blocks"):
            child.to(DEVICE)
            continue
        for block in child:
            weights = dict(block.named_parameters()) | dict(block.named_buffers())
            cpu_offload(
                block,
                execution_device=DEVICE,
                offload_buffers=True,
                state_dict={k: v.detach().cpu() for k, v in weights.items()},
                preload_module_classes=[type(block).__name__],
            )


def load_pipeline(config):
    sys.modules["xformers"] = None
    import diffusers_mlu  # noqa: F401
    from diffusers import FluxPipeline
    from nunchaku.models.transformers.transformer_flux_v2 import (
        NunchakuFluxTransformer2DModelV2,
    )

    set_precision()
    torch.mlu.set_device(0)
    torch.set_num_threads(8)
    torch.mlu.set_per_process_memory_fraction(0.44, 0)
    base = json.loads((MODELS / "lora_bases.json").read_text())["flux_1_dev"][
        "checkpoint"
    ]
    files = {k: v for k, v in base["files"].items() if not k.startswith("transformer/")}
    base_path = download_files(base["repo_id"], base["revision"], files)
    transformer = NunchakuFluxTransformer2DModelV2.from_pretrained(
        hf_hub_download(**config["transformer"]),
        device="cpu",
        torch_dtype=torch.bfloat16,
        offload=False,
    )
    prepare_weights(transformer)
    pipe = FluxPipeline.from_pretrained(
        base_path,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    offload_blocks(transformer)
    for component in (pipe.text_encoder, pipe.text_encoder_2, pipe.vae):
        cpu_offload(component, execution_device=DEVICE)
    prepare_latents = pipe.prepare_latents

    def prepare_noise(
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        # Advance the device generator and keep the pipeline's position IDs.
        _, ids = prepare_latents(
            batch_size,
            num_channels_latents,
            height,
            width,
            dtype,
            device,
            generator,
            latents,
        )
        shape = (batch_size, num_channels_latents, height // 8, width // 8)
        count = batch_size * num_channels_latents * shape[2] * shape[3]
        values = normal_noise(generator.initial_seed(), 0, count, round_words=True)
        raw = torch.from_numpy(values).to(dtype).reshape(shape)
        return pipe._pack_latents(raw, *shape).to(device), ids

    pipe.prepare_latents = prepare_noise
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        MODELS / "cenkrechro_svdq/config.json",
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
