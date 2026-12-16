"""Generate 49-frame KoolCogVideoX-2B clips on MLU590."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.cogvideox_timesteps import set_time_projection
from tianyi.platforms.MLU_590.text_to_video_sd import draw_latents, prepare

CONFIG = Path(__file__).resolve().parents[3] / "models/kool_cogvideox_2b/config.json"
FREQUENCY_SHA256 = "322275f06b09282dbee2091f55fb0760489dfe1a3653e231215a10aed5eb3424"


def project(layer, width, hidden):
    # Match the FP16 rounding between partial products in the A100 T5 projections.
    rows = hidden.reshape(-1, hidden.shape[-1])
    total = None
    for x, weight in zip(rows.split(width, 1), layer.weight.split(width, 1)):
        a, b = x.contiguous(), weight.contiguous().t()
        total = torch.mm(a, b) if total is None else torch.addmm(total, a, b)
    return total.reshape(*hidden.shape[:-1], -1)


def load_pipeline(config):
    from diffusers import CogVideoXPipeline
    from huggingface_hub import snapshot_download
    from transformers import T5EncoderModel

    weights = Path(snapshot_download(**config["checkpoint"]))
    text_encoder = T5EncoderModel.from_pretrained(
        weights / "text_encoder", torch_dtype=torch.float16
    )
    pipe = CogVideoXPipeline.from_pretrained(
        weights,
        text_encoder=text_encoder,
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    set_time_projection(pipe.transformer.time_proj, FREQUENCY_SHA256)
    for block in pipe.text_encoder.encoder.block:
        attention = block.layer[0].SelfAttention
        dense = block.layer[1].DenseReluDense
        for layer in (attention.q, attention.k, attention.v, attention.o):
            layer.forward = partial(project, layer, 1408)
        for layer in (dense.wi_0, dense.wi_1):
            layer.forward = partial(project, layer, 1024)
    return pipe


if __name__ == "__main__":
    sys.modules["bitsandbytes"] = None
    sys.modules["apex.normalization"] = None
    prepare()
    from diffusers.pipelines.cogvideo import pipeline_cogvideox

    with patch.object(pipeline_cogvideox, "randn_tensor", draw_latents):
        run_cli(
            load_pipeline, CONFIG, resident_device="mlu:0", generator_device="mlu:0"
        )
