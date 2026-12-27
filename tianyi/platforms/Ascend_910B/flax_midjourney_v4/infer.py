"""Generate images with Flax Midjourney v4 on Ascend 910B."""

import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
from diffusers import AutoencoderKL, FlaxPNDMScheduler, UNet2DConditionModel
from flax.serialization import msgpack_restore
from flax.traverse_util import flatten_dict
from huggingface_hub import snapshot_download
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32


def load(root, name, cls):
    """Map Flax convolution and dense kernels to the PyTorch state dict."""
    path = root / name
    text = name == "text_encoder"
    if text:
        model = CLIPTextModel(CLIPTextConfig.from_pretrained(path))
    else:
        model = cls.from_config(cls.load_config(path))
    filename = "flax_model.msgpack" if text else "diffusion_flax_model.msgpack"
    raw = msgpack_restore((path / filename).read_bytes())
    result = {}
    for key, value in flatten_dict(raw, sep=".").items():
        if value.dtype != np.float32:
            raise TypeError(f"Expected FP32 for {key}, got {value.dtype}")
        if key.endswith(".kernel"):
            value = value.transpose(3, 2, 0, 1) if value.ndim == 4 else value.T
        key = re.sub(r"\.(kernel|scale|embedding)$", ".weight", key)
        if not key.startswith("time_embedding"):
            key = re.sub(r"_(\d+)\.", r".\1.", key)
        if ".attentions." in key:
            for a, b in [
                ("query", "to_q"),
                ("key", "to_k"),
                ("value", "to_v"),
                ("proj_attn", "to_out.0"),
            ]:
                key = key.replace("." + a + ".", "." + b + ".")
        if key in result:
            raise ValueError(f"Duplicate parameter {key}")
        result[key] = torch.from_numpy(np.array(value, order="C", copy=True))
    model.load_state_dict(result)
    return model.eval()


class Generator:
    """Run CLIP, UNet and VAE on the NPU and keep the Flax PNDM state on CPU."""

    def __init__(self, config):
        root = Path(snapshot_download(**config["checkpoint"]))
        self.clip = load(root, "text_encoder", None).to("npu:0")
        self.vae = load(root, "vae", AutoencoderKL).to("npu:0")
        self.net = load(root, "unet", UNet2DConditionModel).to("npu:0")
        self.tok = CLIPTokenizer.from_pretrained(root / "tokenizer")
        self.scheduler, self.initial = FlaxPNDMScheduler.from_pretrained(
            root / "scheduler"
        )
        self.step = jax.jit(
            lambda state, pred, t, latent: self.scheduler.step(
                state, pred, t, latent
            ).to_tuple()
        )
        self.negative = self.embed("")

    @torch.inference_mode()
    def embed(self, prompt):
        ids = self.tok(
            [prompt],
            padding="max_length",
            max_length=self.tok.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to("npu:0")
        return self.clip(ids)[0]

    @torch.inference_mode()
    def generate(
        self, prompt, *, seed, num_inference_steps, guidance_scale, width, height
    ):
        from PIL import Image

        context = torch.cat([self.negative, self.embed(prompt)])
        shape = (1, 4, height // 8, width // 8)
        state = self.scheduler.set_timesteps(
            self.initial, num_inference_steps=num_inference_steps, shape=shape
        )
        z = (
            jax.random.normal(jax.random.PRNGKey(seed), shape=shape, dtype=jnp.float32)
            * state.init_noise_sigma
        )
        for i in range(num_inference_steps):
            t = state.timesteps[i]
            pair = self.scheduler.scale_model_input(state, jnp.concatenate([z, z]), t)
            x = torch.from_numpy(np.array(pair, copy=True)).to("npu:0")
            ts = torch.full((2,), int(t), device="npu:0", dtype=torch.int32)
            pred = self.net(x, ts, encoder_hidden_states=context).sample
            uncond, cond = jnp.split(jnp.asarray(pred.cpu().numpy()), 2, axis=0)
            z, state = self.step(state, uncond + guidance_scale * (cond - uncond), t, z)
        latent = torch.from_numpy(
            np.array(z * (1 / self.vae.config.scaling_factor), copy=True)
        ).to("npu:0")
        pic = self.vae.decode(latent).sample[0].permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(
            ((pic / 2 + 0.5).clip(0, 1) * 255).round().astype(np.uint8)
        )


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config_path = (
        Path(__file__).resolve().parents[3] / "models/flax_midjourney_v4/config.json"
    )
    run_cli(Generator, config_path, __doc__, generate=Generator.generate)
