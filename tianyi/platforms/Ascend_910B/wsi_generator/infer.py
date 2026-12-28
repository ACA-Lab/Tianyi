"""Generate 256 × 256 histology patches with a captured U-Net on Ascend 910B."""

import torch

from tianyi.models.wsi_generator.infer import (
    BATCH_SIZE,
    SEED,
    STEPS,
    load_model,
    parse_args,
)
from tianyi.platforms.Ascend_910B.ddpm import generate
from tianyi.platforms.Ascend_910B.device import use_fp32


def save_patch(image, args, position):
    image.convert("RGB").save(args.output_dir / f"{args.start + position:06d}.png")


def main():
    args = parse_args()
    args.seed = SEED + args.start
    use_fp32()
    torch.npu.matmul.allow_hf32 = True
    config = {"num_inference_steps": STEPS, "generator_device": "cpu"}
    generate(
        load_model("npu:0"),
        config,
        args,
        batch_size=BATCH_SIZE,
        philox=False,
        save=save_patch,
    )


if __name__ == "__main__":
    main()
