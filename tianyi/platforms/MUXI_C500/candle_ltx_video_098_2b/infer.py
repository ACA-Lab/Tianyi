"""Run the Candle LTX-Video 0.9.8 2B distilled sampler on MetaX C500."""

import json
import subprocess
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from ltx_video.models.autoencoders.causal_video_autoencoder import (
    CausalVideoAutoencoder,
)
from ltx_video.models.autoencoders.vae_encode import un_normalize_latents
from ltx_video.models.transformers.transformer3d import Transformer3DModel

from tianyi.models.candle_ltx_video_098_2b import infer
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MUXI_C500.candle_ltx_video_098_2b.sampling import (
    flow_steps,
    initial_noise,
)
from tianyi.platforms.MUXI_C500.candle_ltx_video_098_2b.text_encoder import (
    encode_prompts,
)

LATENT_SHAPE = (1, 128, 13, 16, 24)
VIDEO_SHAPE = (1, 3, 97, 512, 768)
FPS = 25


def coordinates():
    frame, y, x = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) for n in LATENT_SHAPE[2:]),
        indexing="ij",
    )
    # The causal VAE stores the first frame alone, then groups of eight frames.
    seconds = (frame * 8 - 7).clamp_min(0) / FPS
    return torch.stack([seconds, y * 32, x * 32]).reshape(1, 3, -1).cuda()


def generate(model, vae, grid, embedding, mask, seed):
    torch.manual_seed(seed)
    noise = torch.from_numpy(initial_noise(seed, LATENT_SHAPE))
    latents = noise.flatten(2).transpose(1, 2).contiguous().cuda()
    hidden = embedding.cuda().bfloat16()
    attention_mask = mask.cuda().float()
    for timestep, delta in flow_steps():
        velocity = model(
            latents.bfloat16(),
            indices_grid=grid,
            encoder_hidden_states=hidden,
            encoder_attention_mask=attention_mask,
            timestep=torch.tensor([[timestep / 1000]], device="cuda"),
            return_dict=False,
        )[0]
        latents = latents + velocity.float() * delta

    latents = latents.transpose(1, 2).reshape(LATENT_SHAPE).contiguous()
    latents = un_normalize_latents(latents, vae, True)
    latents = latents * 0.975 + torch.randn_like(latents) * 0.025
    torch.cuda.empty_cache()
    video = vae.decode(
        latents.bfloat16(),
        target_shape=VIDEO_SHAPE,
        timestep=torch.tensor([0.05], device="cuda"),
        return_dict=False,
    )[0]
    pixels = ((video * 0.5 + 0.5).clamp(0, 1) * 255).byte()
    return pixels[0].permute(1, 2, 3, 0).cpu().numpy()


def save_video(frames, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "768x512",
            "-framerate",
            str(FPS),
            "-i",
            "pipe:0",
            "-frames:v",
            "97",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            "-pix_fmt",
            "rgb24",
            output,
        ],
        input=frames.tobytes(),
        check=True,
    )


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    root = Path(snapshot_download(**config["checkpoint"]))
    embeddings = encode_prompts(root / "text_encoder_gguf", requests)
    checkpoint = str(root / config["unified_checkpoint"])
    vae = CausalVideoAutoencoder.from_pretrained(checkpoint).eval().bfloat16().cuda()
    model = Transformer3DModel.from_pretrained(checkpoint).eval().bfloat16().cuda()
    grid = coordinates()
    for row, (embedding, mask) in zip(requests, embeddings, strict=True):
        frames = generate(model, vae, grid, embedding, mask, row["seed"])
        save_video(frames, Path(row["output"]))


if __name__ == "__main__":
    main()
