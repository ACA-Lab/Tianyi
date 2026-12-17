"""Generate a video with the OpenVid STDiT 16-frame checkpoint."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from mmengine.runner import set_random_seed
from openvid.datasets import save_sample
from openvid.registry import MODELS, SCHEDULERS, build_module

from tianyi.models.video_diffusion import read_requests


def load_pipeline(config, *, device="cuda"):
    dtype = torch.bfloat16
    vae = build_module(
        {
            "type": "VideoAutoencoderKL",
            "from_pretrained": snapshot_download(**config["vae"]),
            "micro_batch_size": 2,
        },
        MODELS,
    )
    latent_size = vae.get_latent_size(
        (config["num_frames"], config["height"], config["width"])
    )
    encoder = build_module(
        {
            "type": "t5",
            "from_pretrained": snapshot_download(**config["text_encoder"]),
            "model_max_length": 120,
        },
        MODELS,
        device="cpu",
    )
    model = build_module(
        {
            "type": "STDiT-XL/2",
            "from_pretrained": hf_hub_download(**config["checkpoint"]),
            "space_scale": 1.0,
            "time_scale": 1.0,
            "enable_flashattn": False,
            "enable_layernorm_kernel": False,
        },
        MODELS,
        input_size=latent_size,
        in_channels=vae.out_channels,
        caption_channels=encoder.output_dim,
        model_max_length=encoder.model_max_length,
        dtype=dtype,
        enable_sequence_parallelism=False,
    )
    encoder.y_embedder = model.y_embedder
    scheduler = build_module(
        {
            "type": "iddpm",
            "num_sampling_steps": config["steps"],
            "cfg_scale": config["guidance_scale"],
        },
        SCHEDULERS,
    )
    return (
        model.to(device, dtype).eval(),
        vae.to(device, dtype).eval(),
        encoder,
        scheduler,
        latent_size,
    )


@torch.no_grad()
def main(*, device="cuda"):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model, vae, encoder, scheduler, latent_size = load_pipeline(config, device=device)
    for request in requests:
        set_random_seed(seed=request["seed"])
        latents = scheduler.sample(
            model,
            encoder,
            z_size=(vae.out_channels, *latent_size),
            prompts=[request["prompt"]],
            device=device,
        )
        video = vae.decode(latents.to(torch.bfloat16))[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        save_sample(video, fps=config["fps"], save_path=str(output.with_suffix("")))


if __name__ == "__main__":
    main()
