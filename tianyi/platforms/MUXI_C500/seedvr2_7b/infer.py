"""Restore RGB frames with the standard SeedVR2 7B checkpoint on MetaX C500."""

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torchvision.transforms import functional as video_transforms

from tianyi.models.seedvr2_7b.infer import load_model, restore_sequence


@torch.no_grad()
def modulate(module, hid, emb, layer, mode, **kwargs):
    # Each window has one conditioning vector shared across all its tokens.
    channels = emb.cpu().reshape(module.dim, len(module.layers), 3)
    values = channels[:, module.layers.index(layer)]

    def factor(index, name):
        weight = getattr(module, f"{layer}_{name}").cpu()
        return (values[:, index].float() + weight.float()).to(weight.dtype).float()

    # Compute on CPU to preserve BF16 rounding between the multiply and add.
    x = hid.cpu().float()
    if mode == "out":
        x = x * factor(2, "gate")
    else:
        x = (x * factor(1, "scale")).bfloat16().float() + factor(0, "shift")
    return x.bfloat16().to(hid.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frames = sorted(args.frames.glob("*.png"))
    if not frames:
        parser.error(f"No input PNGs in {args.frames}")

    model = load_model("standard")
    runner, _ = model
    for block in runner.dit.blocks:
        for branch in (block.ada.vid, block.ada.txt):
            branch.forward = partial(modulate, branch)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    resize = partial(video_transforms.resize, antialias=True)
    with patch.object(video_transforms, "resize", resize):
        outputs = restore_sequence(model, frames, seed=args.seed)
        for path, image in zip(frames, outputs, strict=True):
            image.save(args.output_dir / path.name)


if __name__ == "__main__":
    main()
