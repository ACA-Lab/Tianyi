"""Generate video with AIdeaLab-VideoJP's CogVideoX transformer and Japanese text encoder."""

import json
from pathlib import Path

import torch
from diffusers import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from torchvision.transforms.functional import to_pil_image
from transformers import AutoModelForCausalLM, AutoTokenizer

from tianyi.models.video_diffusion import read_requests


def encode(text, tokenizer, encoder, max_length):
    inputs = tokenizer(
        text,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    ).to(encoder.device)
    return (
        encoder(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            output_hidden_states=True,
        )
        .hidden_states[-1]
        .to(torch.bfloat16)
    )


def sample(transformer, positive, negative, config, seed, draw=torch.randn):
    spatial = config["spatial_compression"]
    shape = (
        1,
        config["frames"] // config["temporal_compression"],
        config["latent_channels"],
        config["height"] // spatial,
        config["width"] // spatial,
    )
    torch.manual_seed(seed)
    latents = draw(shape, device=positive.device, dtype=torch.float32).to(
        torch.bfloat16
    )
    steps, epsilon = config["steps"], config["epsilon"]
    dt = 1.0 / steps
    for i in range(steps):
        time = torch.ones(1, device=positive.device) * (i / steps)
        timestep = (1000 - epsilon) * (1 - time) + epsilon
        pos = transformer(
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=positive,
            image_rotary_emb=None,
        ).sample
        neg = transformer(
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=negative,
            image_rotary_emb=None,
        ).sample
        prediction = neg + config["guidance"] * (pos - neg)
        latents = latents + dt * prediction
    return latents


@torch.inference_mode()
def main(*, device="cuda", prepare=None, draw=torch.randn):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    text_model = snapshot_download(**config["text_encoder"])
    tokenizer = AutoTokenizer.from_pretrained(text_model)
    options = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    encoder = (
        AutoModelForCausalLM.from_pretrained(text_model, **options).to(device).eval()
    )
    transformer = (
        CogVideoXTransformer3DModel.from_pretrained(
            snapshot_download(**config["transformer"]), **options
        )
        .to(device)
        .eval()
    )
    vae = (
        AutoencoderKLCogVideoX.from_pretrained(
            snapshot_download(**config["vae"]), subfolder="vae", **options
        )
        .to(device)
        .eval()
    )
    if prepare is not None:
        prepare(encoder, transformer)
    vae.enable_slicing()
    vae.enable_tiling()
    for row in requests:
        positive = encode(row["prompt"], tokenizer, encoder, config["max_length"])
        negative = encode("", tokenizer, encoder, config["max_length"])
        latents = sample(transformer, positive, negative, config, row["seed"], draw)
        video = vae.decode(
            (latents / vae.config.scaling_factor).permute(0, 2, 1, 3, 4)
        ).sample
        frames = (video[0] / 2 + 0.5).clamp(0, 1).transpose(0, 1).float().cpu()
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(
            [to_pil_image(frame) for frame in frames], str(output), fps=config["fps"]
        )


if __name__ == "__main__":
    main()
