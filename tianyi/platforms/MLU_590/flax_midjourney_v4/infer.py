"""Generate images with Flax Midjourney v4 Diffusion on MLU590."""

import json
import os
import socket
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from multiprocessing.connection import Connection
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flax_midjourney_v4.weights import load_flax_weights
from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"


@contextmanager
def scheduler_worker(config):
    parent, child = socket.socketpair()
    env = dict(
        os.environ,
        PYTHONPATH=os.environ["TIANYI_FLAX_CPU_PATH"],
        JAX_PLATFORMS="cpu",
        USE_TORCH="0",
        USE_FLAX="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    script = Path(__file__).with_name("jax_scheduler.py")
    with child, Connection(parent.detach()) as connection:
        worker = subprocess.Popen(
            [sys.executable, script, str(child.fileno()), config],
            env=env,
            pass_fds=(child.fileno(),),
        )
        child.close()
        try:

            def call(action, *args):
                connection.send((action, *args))
                return connection.recv()

            yield call
        finally:
            connection.close()
            worker.wait(timeout=30)


def approximate_gelu(self, value):
    return torch.nn.functional.gelu(value, approximate="tanh")


def load_pipeline(config, *, resources):
    sys.modules["transformer_engine"] = None
    from diffusers import utils

    utils.import_utils._xformers_available = False
    utils.import_utils._peft_available = False

    from diffusers import AutoencoderKL, UNet2DConditionModel
    from diffusers.models.activations import GEGLU
    from diffusers.models.attention_processor import AttnProcessor
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    set_precision(convolution_tf32=False)
    root = Path(snapshot_download(**config["checkpoint"]))

    with torch.device("meta"):
        clip_config = CLIPTextConfig.from_pretrained(
            root / "text_encoder", local_files_only=True
        )
        clip_config._attn_implementation = "eager"
        clip = CLIPTextModel(clip_config)
        unet = UNet2DConditionModel.from_config(
            json.loads((root / "unet/config.json").read_text())
        )
        vae = AutoencoderKL.from_config(
            json.loads((root / "vae/config.json").read_text())
        )
    load_flax_weights(clip, root / "text_encoder/flax_model.msgpack")
    embedding = clip.text_model.embeddings
    embedding.register_buffer(
        "position_ids",
        torch.arange(embedding.position_embedding.num_embeddings).unsqueeze(0),
        persistent=False,
    )
    load_flax_weights(
        unet, root / "unet/diffusion_flax_model.msgpack", split_layer_indices=True
    )
    load_flax_weights(
        vae,
        root / "vae/diffusion_flax_model.msgpack",
        split_layer_indices=True,
        legacy_vae=True,
    )

    for layer in unet.modules():
        if isinstance(layer, GEGLU):
            layer.gelu = MethodType(approximate_gelu, layer)
    unet.set_attn_processor(AttnProcessor())
    vae.set_attn_processor(AttnProcessor())
    for component in (clip, unet, vae):
        component.eval().to(DEVICE)

    tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    scheduler = resources.enter_context(
        scheduler_worker(root / "scheduler/scheduler_config.json")
    )
    return clip, unet, vae, tokenizer, scheduler


@torch.inference_mode()
def generate(
    pipeline, prompt, *, seed, width, height, num_inference_steps, guidance_scale
):
    clip, unet, vae, tokenizer, call = pipeline
    ids = tokenizer(
        ["", prompt],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(DEVICE)
    context = torch.cat([clip(row.unsqueeze(0))[0] for row in ids])
    latents, timesteps = call(
        "start",
        seed,
        (1, unet.config.in_channels, height // 8, width // 8),
        num_inference_steps,
        guidance_scale,
    )
    for step in timesteps:
        sample = torch.from_numpy(np.concatenate((latents, latents))).to(DEVICE)
        timestep = torch.full((2,), int(step), device=DEVICE, dtype=torch.int32)
        prediction = unet(sample, timestep, encoder_hidden_states=context).sample
        latents = call("advance", prediction.cpu().numpy())
    latent = torch.from_numpy(call("decode")).to(DEVICE)
    image = vae.decode(latent).sample.cpu().numpy()
    return Image.fromarray(call("pixels", image))


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/flax_midjourney_v4/config.json"
    )
    with ExitStack() as resources:
        run_cli(
            partial(load_pipeline, resources=resources),
            config,
            __doc__,
            generate=generate,
        )
