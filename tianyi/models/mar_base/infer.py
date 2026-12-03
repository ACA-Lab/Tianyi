"""Sample 256-pixel ImageNet classes with MAR-Base and its KL-16 autoencoder."""

import argparse
from pathlib import Path

import mar_source
import numpy as np
import torch
from mar_source.mar import mar_base
from mar_source.vae import AutoencoderKL
from safetensors.torch import load_file
from torchvision.utils import save_image


def load_model():
    root = Path(mar_source.__file__).parent
    model = mar_base(
        buffer_size=64, diffloss_d=6, diffloss_w=1024, num_sampling_steps="100"
    ).cuda()
    model.load_state_dict(load_file(root / "mar-base.safetensors"))
    vae = AutoencoderKL(
        embed_dim=16, ch_mult=(1, 1, 2, 2, 4), ckpt_path=str(root / "kl16.safetensors")
    )
    return model.eval(), vae.cuda().eval()


@torch.inference_mode()
def generate(model, vae, label, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    with torch.autocast("cuda", dtype=torch.float16):
        tokens = model.sample_tokens(
            bsz=1,
            num_iter=64,
            cfg=4,
            cfg_schedule="constant",
            labels=torch.tensor([label], device="cuda"),
            temperature=1.0,
            progress=False,
        )
        return vae.decode(tokens / 0.2325)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--class-labels", type=int, nargs="+", required=True, metavar="LABEL"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for the first label, incremented for each image",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, vae = load_model()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for i, label in enumerate(args.class_labels):
        image = generate(model, vae, label, args.seed + i)
        save_image(
            image,
            args.output_dir / f"{i:03d}.png",
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )


if __name__ == "__main__":
    main()
