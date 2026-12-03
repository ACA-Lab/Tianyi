"""Sample the LightningDiT-XL/1 checkpoint with its publisher's Euler solver."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from huggingface_hub import hf_hub_download
from models.lightningdit import LightningDiT_models
from PIL import Image
from tokenizer.vavae import VA_VAE
from transport import Sampler, create_transport


def load_model(config):
    checkpoint = hf_hub_download(**config["checkpoint"])
    model = LightningDiT_models["LightningDiT-XL/1"](
        input_size=16,
        num_classes=1000,
        use_qknorm=False,
        use_swiglu=True,
        use_rope=True,
        use_rmsnorm=True,
        wo_shift=False,
        in_channels=32,
        learn_sigma=False,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("ema", state))
    return model.eval().cuda()


def load_vae(source):
    checkpoint = hf_hub_download(**source)
    stats_path = hf_hub_download(
        repo_id=source["repo_id"],
        revision=source["revision"],
        filename="latents_stats.pt",
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "vae.yaml"
        path.write_text(
            yaml.safe_dump(
                {"ckpt_path": checkpoint, "model": {"params": {"embed_dim": 32}}}
            )
        )
        vae = VA_VAE(str(path))
    stats = torch.load(stats_path, map_location="cpu", weights_only=True)
    return vae, stats["mean"].cuda(), stats["std"].cuda()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--label", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.count <= 1000:
        parser.error("--count must be between 1 and 1000")
    if args.label is not None and not 0 <= args.label < 1000:
        parser.error("--label must be between 0 and 999")

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    sampling = config["sampling"]
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_model(config)
    vae, latent_mean, latent_std = load_vae(config["vae"])
    transport = create_transport(
        "Linear", "velocity", None, None, None, use_cosine_loss=True, use_lognorm=True
    )
    solve = Sampler(transport).sample_ode(
        sampling_method="euler",
        num_steps=sampling["steps"],
        atol=1e-6,
        rtol=1e-3,
        reverse=False,
        timestep_shift=sampling["timestep_shift"],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    batch_size = sampling["batch_size"]
    for start in range(0, args.count, batch_size):
        positions = range(start, min(start + batch_size, args.count))
        latent = torch.cat(
            [
                torch.randn(
                    (1, model.in_channels, 16, 16),
                    generator=torch.Generator(device="cuda").manual_seed(args.seed + i),
                    device="cuda",
                )
                for i in positions
            ]
        )
        labels = [i if args.label is None else args.label for i in positions]
        labels = torch.tensor(labels + [1000] * len(positions), device="cuda")
        images = solve(
            torch.cat((latent, latent)),
            model.forward_with_cfg,
            y=labels,
            cfg_scale=sampling["guidance_scale"],
            cfg_interval=True,
            cfg_interval_start=sampling["guidance_start"],
        )[-1]
        images = vae.decode_to_images(images.chunk(2)[0] * latent_std + latent_mean)
        for position, image in zip(positions, images):
            Image.fromarray(image).save(args.output_dir / f"{position:06d}.png")


if __name__ == "__main__":
    main()
