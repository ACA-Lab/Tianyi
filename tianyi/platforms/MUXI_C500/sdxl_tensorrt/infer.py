"""Run the published SDXL ONNX models through PyTorch on MetaX C500."""

from pathlib import Path

import onnx
import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler
from huggingface_hub import snapshot_download
from onnx2torch import convert
from PIL import Image
from transformers import CLIPTokenizer

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_clip(path, width):
    model = onnx.load(path)
    # The SDXL denoiser consumes the penultimate CLIP activations.
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(
            "hidden_states", onnx.TensorProto.FLOAT, ["B", 77, width]
        )
    )
    return convert(model).eval().to("cuda")


def load_pipeline(config):
    graph = Path(snapshot_download(**config["onnx"])) / "sdxl-1.0-base"
    base = download_files(**config["base"])
    tokenizers = [
        CLIPTokenizer.from_pretrained(base / name, local_files_only=True)
        for name in ("tokenizer", "tokenizer_2")
    ]
    clips = [
        load_clip(graph / name / "model.onnx", width)
        for name, width in (("clip.opt", 768), ("clip2.opt", 1280))
    ]
    unet = convert(onnx.load(graph / "unetxl.opt/model.onnx")).eval().to("cuda")
    vae = AutoencoderKL.from_pretrained(
        base,
        subfolder="vae",
        variant="fp16",
        torch_dtype=torch.float32,
        local_files_only=True,
    ).to("cuda")
    scheduler = EulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler")
    return tokenizers, clips, unet, vae, scheduler


@torch.inference_mode()
def generate(
    runtime, prompt, *, seed, width, height, num_inference_steps, guidance_scale
):
    tokenizers, clips, unet, vae, scheduler = runtime
    scheduler.set_timesteps(num_inference_steps, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    latents = (
        torch.randn(
            (1, 4, height // 8, width // 8),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
        * scheduler.init_noise_sigma
    )
    embeddings = []
    with torch.autocast("cuda"):
        for tokenizer, clip in zip(tokenizers, clips, strict=True):
            outputs = []
            for text in ("", prompt):
                tokens = tokenizer(
                    [text],
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(device="cuda", dtype=torch.int32)
                outputs.append(clip(tokens))
            embeddings.append(torch.cat([result[1] for result in outputs]).half())
        pooled = torch.cat([result[0] for result in outputs]).half()
        hidden = torch.cat(embeddings, dim=-1)
        time_ids = torch.tensor(
            [[height, width, 0, 0, height, width]] * 2,
            device="cuda",
            dtype=torch.float16,
        )
        for timestep in scheduler.timesteps:
            sample = scheduler.scale_model_input(
                torch.cat([latents, latents]), timestep
            )
            noise = unet(sample, timestep.float().reshape(1), hidden, pooled, time_ids)
            uncond, cond = noise.chunk(2)
            guided = uncond + guidance_scale * (cond - uncond)
            latents = scheduler.step(guided, timestep, latents, return_dict=False)[0]
    image = vae.decode((latents / 0.13025).float()).sample[0]
    pixels = ((image + 1) * 255 / 2).clamp(0, 255)
    return Image.fromarray(
        pixels.permute(1, 2, 0).round().to(torch.uint8).cpu().numpy()
    )


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/sdxl_tensorrt/config.json"
    run_cli(load_pipeline, config, __doc__, generate=generate)
