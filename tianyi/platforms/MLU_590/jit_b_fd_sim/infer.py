"""Generate class-conditioned images with JiT-B FD-SIM on MLU590."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from huggingface_hub import hf_hub_download
from models.denoiser_jit import JiTDenoiser_models
from torchvision.utils import save_image
from utils.sampling_util import generate_images

from tianyi.platforms.MLU_590.precision import set_precision

REPO_ID = "shy0423/JiT-B-FD-SIM-bs1024"
REVISION = "59b4b42937e17f0b05cf98350d32a0b7b9858118"
CHECKPOINT = "checkpoints/JiT-B_FD-SIM_bs1024_step62500.pth"
CHECKPOINT_SHA256 = "4074fa901aca16ee388d1f23ae5a2bead12af64bb3aea8ee070dfd69c89b4696"


def load_model(checkpoint):
    checkpoint = checkpoint or Path(
        hf_hub_download(REPO_ID, CHECKPOINT, revision=REVISION)
    )
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Expected the evaluated JiT-B FD-SIM bs1024 checkpoint")
    model = JiTDenoiser_models["JiT_B"](
        img_size=256,
        num_classes=1000,
        label_drop_prob=0.1,
        attn_dropout=0.0,
        proj_dropout=0.0,
        P_mean=-0.8,
        P_std=0.8,
        t_eps=0.05,
        rope_2d=True,
        learned_pe=True,
        legacy_time_convention=True,
    )
    model = model.mlu().eval()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    )
    return model


@torch.inference_mode()
def generate(model, args):
    sampling = SimpleNamespace(
        num_sampling_steps=1,
        sampling_method="euler",
        cfg=1.0,
        interval_min=0.1,
        interval_max=1.0,
        same_noise=False,
        enable_amp=True,
        amp_dtype=torch.bfloat16,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, label in enumerate(args.class_labels):
        seed = args.seed + index
        torch.manual_seed(seed)
        torch.mlu.manual_seed_all(seed)
        labels = torch.tensor([label], device="mlu", dtype=torch.long)
        image = generate_images(sampling, model, labels=labels, cfg=sampling.cfg)[0]
        save_image(
            image.float(),
            args.output_dir / f"sample_{index:03d}_seed{seed}_label{label:04d}.png",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-labels", nargs="+", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/jit_b_fd_sim")
    )
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if any(not 0 <= label < 1000 for label in args.class_labels):
        parser.error("--class-labels must be in the ImageNet range 0–999")
    set_precision()
    generate(load_model(args.checkpoint), args)


if __name__ == "__main__":
    main()
