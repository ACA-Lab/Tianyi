"""Generate class-conditioned ImageNet images with Stable Velocity."""

import argparse
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download, snapshot_download
from models.sit import SiT_models
from PIL import Image
from samplers import euler_maruyama_sampler

CLASSES = 1000


def load_model(*, device="cuda", checkpoint_device="cuda:0"):
    checkpoint = hf_hub_download(
        "linYD0718/stable-velocity",
        "checkpoints/3000000.pt",
        revision="9758f047d658245ee43d44c53222264ce79583cf",
    )
    vae = snapshot_download(
        "stabilityai/sd-vae-ft-ema",
        revision="f04b2c4b98319346dad8c65879f680b1997b204a",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    model = SiT_models["SiT-XL/2"](
        input_size=32,
        num_classes=CLASSES,
        use_cfg=True,
        z_dims=[768],
        encoder_depth=8,
        use_projector=True,
        use_irepa=False,
        fused_attn=False,
        qk_norm=False,
    ).to(device)
    model.load_state_dict(
        torch.load(checkpoint, map_location=checkpoint_device, weights_only=False)[
            "ema"
        ]
    )
    decoder = (
        AutoencoderKL.from_pretrained(vae, local_files_only=True).to(device).eval()
    )
    return model.eval(), decoder


@torch.inference_mode()
def generate(
    model, decoder, class_id, seed, *, device="cuda", sampler=euler_maruyama_sampler
):
    torch.manual_seed(seed)
    if device == "mlu:0":
        torch.mlu.manual_seed_all(seed)
    noise = torch.randn(1, model.in_channels, 32, 32, device=device)
    label = torch.tensor([class_id], dtype=torch.long, device=device)
    sample = sampler(
        model=model,
        latents=noise,
        y=label,
        num_steps=250,
        cfg_scale=1.8,
        guidance_low=0.0,
        guidance_high=0.7,
        prediction_type="v",
        path_type="linear",
        edm_schedule=False,
    )
    sample = sample.float().to(device)
    scale = sample.new_full((1, 4, 1, 1), 0.18215)
    decoded = decoder.decode(sample / scale).sample
    pixels = (255 * ((decoded + 1) / 2)).clamp(0, 255)
    return Image.fromarray(
        pixels[0].permute(1, 2, 0).to("cpu", dtype=torch.uint8).numpy()
    )


def main(*, load=load_model, render=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1:
        parser.error("--start must be nonnegative and --count must be positive")

    model, decoder = load()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.start, args.start + args.count):
        image = render(model, decoder, position % CLASSES, args.seed_base + position)
        image.save(args.output_dir / f"{position:06d}.png")


if __name__ == "__main__":
    main()
