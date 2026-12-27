"""Generate ImageNet class-conditioned images with Luma IMM."""

import argparse
import pickle
from pathlib import Path

import dnnlib
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf
from PIL import Image
from torch.nn.functional import one_hot
from torch_utils import misc

CONFIG = Path("/opt/tianyi/imm/configs/im256_generate_images.yaml")
SAMPLER = "8_steps_cfg1.5_pushforward_uniform"


def load_model(device="cuda", *, read_checkpoint=pickle.load):
    checkpoint = hf_hub_download(
        "lumaai/imm",
        "imagenet256_s_a1.pkl",
        revision="b752647dc2678a1f6bcb3a14ad5009b6e19f3b9a",
    )
    vae = snapshot_download(
        "stabilityai/sd-vae-ft-ema",
        revision="f04b2c4b98319346dad8c65879f680b1997b204a",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    config = OmegaConf.load(CONFIG)
    config.network.temb_type = "identity"
    config.encoder.vae_name = vae
    if device == "cuda":
        torch.backends.cudnn.benchmark = config.eval.cudnn_benchmark
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    model = (
        dnnlib.util.construct_class_by_name(
            **config.network,
            img_resolution=config.resolution,
            img_channels=config.channels,
            label_dim=config.label_dim,
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    with Path(checkpoint).open("rb") as source:
        misc.copy_params_and_buffers(
            read_checkpoint(source)["ema"], model, require_all=True
        )
    encoder = dnnlib.util.construct_class_by_name(**config.encoder)
    return model, encoder, config.sampling[SAMPLER]


@torch.inference_mode()
def generate(model, encoder, sampler, labels, seeds):
    shape = (model.img_channels, model.img_resolution, model.img_resolution)
    latents = torch.stack(
        [
            torch.randn(
                shape,
                generator=torch.Generator(device="cuda").manual_seed(seed),
                device="cuda",
            )
            * model.sigma_data
            for seed in seeds
        ]
    ).to(torch.float64)
    return decode(encoder, sample(model, sampler, latents, labels))


def sample(model, sampler, latents, labels):
    classes = one_hot(
        torch.tensor(labels, device=latents.device), num_classes=model.label_dim
    ).float()
    times = torch.linspace(
        model.T,
        model.eps,
        sampler.num_steps + 1,
        dtype=torch.float64,
        device=latents.device,
    )
    for current, following in zip(times[:-1], times[1:]):
        latents = model.cfg_forward(
            latents,
            current,
            following,
            class_labels=classes,
            cfg_scale=sampler.cfg_scale,
        ).to(torch.float64)
    return latents


def decode(encoder, latents):
    pixels = encoder.decode(latents).detach().cpu().permute(0, 2, 3, 1).numpy()
    return [Image.fromarray(image) for image in pixels]


def main(load=load_model, generate_images=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--class-id", type=int, required=True, choices=range(1000), metavar="0..999"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    (image,) = generate_images(*load(), [args.class_id], [args.seed])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)


if __name__ == "__main__":
    main()
