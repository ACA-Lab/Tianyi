"""Generate 16-frame clips with OpenVid STDiT on Ascend 910B."""

import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from huggingface_hub import hf_hub_download, snapshot_download
from openvid.models.stdit.stdit import STDiT_XL_2
from openvid.models.text_encoder.t5 import T5Encoder
from openvid.models.vae.vae import VideoAutoencoderKL
from openvid.schedulers.iddpm import IDDPM

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise
from tianyi.platforms.Ascend_910B.wan import write_video

CONFIG = Path(__file__).resolve().parents[3] / "models/openvid_stdit/config.json"


def load_pipeline(config):
    vae = VideoAutoencoderKL(
        from_pretrained=snapshot_download(**config["vae"]), micro_batch_size=2
    )
    size = vae.get_latent_size(
        (config["num_frames"], config["height"], config["width"])
    )
    encoder = T5Encoder(
        from_pretrained=snapshot_download(**config["text_encoder"]),
        device="cpu",
        model_max_length=120,
    )
    model = STDiT_XL_2(
        from_pretrained=hf_hub_download(**config["checkpoint"]),
        input_size=size,
        in_channels=vae.out_channels,
        caption_channels=encoder.output_dim,
        model_max_length=encoder.model_max_length,
        space_scale=1.0,
        time_scale=1.0,
        enable_flashattn=False,
        enable_layernorm_kernel=False,
        enable_sequence_parallelism=False,
        dtype=torch.bfloat16,
    )
    encoder.y_embedder = model.y_embedder
    scheduler = IDDPM(
        num_sampling_steps=config["steps"], cfg_scale=config["guidance_scale"]
    )
    model.to("npu", torch.bfloat16).eval()
    vae.to("npu", torch.bfloat16).eval()
    return model, vae, encoder, scheduler, (vae.out_channels, *size)


def save_video(video, output, fps):
    pixels = video.cpu().clamp_(-1, 1).add_(1).div_(2)
    frames = pixels.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 3, 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_video(output, frames.to(torch.uint8), fps, video_codec="h264")


@torch.no_grad()
def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = True
    torch.npu.conv.allow_hf32 = True
    model, vae, encoder, scheduler, size = load_pipeline(config)
    for request in requests:
        torch.manual_seed(request["seed"])
        scheduler.noise = PhiloxNoise(request["seed"])
        latents = scheduler.sample(
            model, encoder, z_size=size, prompts=[request["prompt"]], device="npu"
        )
        video = vae.decode(latents.to(torch.bfloat16))[0]
        save_video(video, Path(request["output"]), config["fps"])


if __name__ == "__main__":
    main()
