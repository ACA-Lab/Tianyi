"""Run the Flax Midjourney v4 weights in FP32 on MetaX C500."""

from functools import partial
from pathlib import Path

import jax
import numpy as np
import torch
from diffusers import AutoencoderKL, FlaxPNDMScheduler, UNet2DConditionModel
from diffusers.models.modeling_pytorch_flax_utils import (
    load_flax_checkpoint_in_pytorch_model,
)
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer
from transformers.modeling_flax_pytorch_utils import (
    load_flax_checkpoint_in_pytorch_model as load_clip,
)

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/flax_midjourney_v4/config.json"


def load_vae(path):
    vae = AutoencoderKL.from_config(AutoencoderKL.load_config(path))
    # The Flax checkpoint predates the to_q, to_k and to_v projection names.
    vae._temp_convert_self_to_deprecated_attention_blocks()
    load_flax_checkpoint_in_pytorch_model(vae, path / "diffusion_flax_model.msgpack")
    vae._undo_temp_convert_self_to_deprecated_attention_blocks()
    return vae


class Sampler:
    def __init__(self, config):
        root = Path(snapshot_download(**config["checkpoint"]))
        self.tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer")
        text = root / "text_encoder"
        encoder = CLIPTextModel(CLIPTextConfig.from_pretrained(text))
        load_clip(encoder, text / "flax_model.msgpack")
        self.encoder = encoder.eval().to("cuda")
        self.unet = UNet2DConditionModel.from_pretrained(
            root / "unet", from_flax=True
        ).to("cuda")
        self.vae = load_vae(root / "vae").eval().to("cuda")
        self.scheduler, self.state = FlaxPNDMScheduler.from_pretrained(
            root / "scheduler"
        )
        self.step = jax.jit(partial(self.scheduler.step, return_dict=False))

    @torch.inference_mode()
    def generate(
        self, prompt, *, seed, width, height, num_inference_steps, guidance_scale
    ):
        tokens = self.tokenizer(
            ["", prompt],
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        context = self.encoder(tokens.input_ids.to("cuda"))[0]
        shape = (1, self.unet.config.in_channels, height // 8, width // 8)
        state = self.scheduler.set_timesteps(self.state, num_inference_steps, shape)
        latents = (
            jax.random.normal(jax.random.PRNGKey(seed), shape) * state.init_noise_sigma
        )

        # Flax PNDM repeats a timestep. The original pipeline runs exactly 50 updates.
        for t in state.timesteps[:num_inference_steps]:
            inputs = torch.tensor(np.asarray(latents), device="cuda").repeat(2, 1, 1, 1)
            noise = self.unet(inputs, int(t), encoder_hidden_states=context).sample
            uncond, text = noise.chunk(2)
            guided = uncond + guidance_scale * (text - uncond)
            latents, state = self.step(state, guided.cpu().numpy(), t, latents)

        scaled = (1 / self.vae.config.scaling_factor) * latents
        image = self.vae.decode(torch.tensor(np.asarray(scaled), device="cuda")).sample
        pixels = image[0].permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(
            ((pixels / 2 + 0.5).clip(0, 1) * 255).round().astype(np.uint8)
        )


if __name__ == "__main__":
    run_cli(Sampler, CONFIG, __doc__, generate=Sampler.generate)
