"""Generate 512 × 512 images from the SDXL Turbo TensorRT release on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import AutoencoderKL, EulerAncestralDiscreteScheduler
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPTokenizer

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sdxl_turbo_tensorrt.graph import Graph

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxl_turbo_tensorrt/config.json"


class Turbo:
    def __init__(self, config):
        torch.mlu.set_device(0)
        torch.backends.mlu.matmul.allow_tf32 = False
        base = Path(snapshot_download(**config["base"]))
        graphs = Path(snapshot_download(**config["onnx"]))
        self.tokenizer = CLIPTokenizer.from_pretrained(base / "tokenizer")
        self.tokenizer_2 = CLIPTokenizer.from_pretrained(base / "tokenizer_2")
        self.clip = Graph(graphs / "clip.opt/model.onnx", "hidden_states")
        self.clip_2 = Graph(
            graphs / "clip2.opt/model.onnx", "hidden_states", "text_embeddings"
        )
        self.unet = Graph(graphs / "unetxl.opt/model.onnx", "latent")
        self.scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
            base / "scheduler"
        )
        self.vae = (
            AutoencoderKL.from_pretrained(base / "vae", torch_dtype=torch.float32)
            .eval()
            .to("mlu")
        )


def tokens(tokenizer, prompt):
    batch = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    return batch.input_ids.to("mlu", dtype=torch.int32)


@torch.inference_mode()
def generate(pipe, prompt, *, seed, width, height, num_inference_steps, **sampling):
    (first,) = pipe.clip(input_ids=tokens(pipe.tokenizer, prompt))
    second, pooled = pipe.clip_2(input_ids=tokens(pipe.tokenizer_2, prompt))
    context = torch.cat([first, second], dim=-1).half()
    sizes = torch.tensor(
        [[height, width, 0, 0, height, width]], dtype=torch.float16, device="mlu"
    )
    generator = torch.Generator(device="mlu:0").manual_seed(seed)
    scheduler = pipe.scheduler
    scheduler.set_timesteps(num_inference_steps, device="mlu")
    latents = torch.randn(
        (1, 4, height // 8, width // 8), device="mlu", generator=generator
    )
    latents = (latents * scheduler.init_noise_sigma).half()

    # Only the FP32 VAE uses CNNL TF32 convolutions.
    torch.backends.cnnl.allow_tf32 = False
    try:
        for t in scheduler.timesteps:
            (noise,) = pipe.unet(
                sample=scheduler.scale_model_input(latents, t).float(),
                timestep=t.float().reshape(1),
                encoder_hidden_states=context,
                text_embeds=pooled.half(),
                time_ids=sizes,
            )
            latents = scheduler.step(noise, t, latents, generator=generator).prev_sample
    finally:
        torch.backends.cnnl.allow_tf32 = True
    scaled = latents * (1.0 / pipe.vae.config.scaling_factor)
    image = pipe.vae.decode(scaled.float()).sample[0]
    pixels = ((image + 1) * 127.5).clamp(0, 255).round().byte()
    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


if __name__ == "__main__":
    run_cli(Turbo, CONFIG, __doc__, generate=generate)
