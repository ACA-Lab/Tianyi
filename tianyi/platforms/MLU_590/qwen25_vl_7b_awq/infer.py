"""Answer an image question with Qwen2.5-VL 7B AWQ on MLU590."""

import argparse
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from awq.modules.linear import gemm as linear
from awq.modules.triton import gemm
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from tianyi.models.qwen25_vl_7b_awq.infer import answer, checkpoint
from tianyi.platforms.MLU_590.precision import set_precision


def load(directory, device):
    torch.mlu.set_device(device)
    set_precision()
    if linear.awq_ext is not None or not linear.TRITON_AVAILABLE:
        raise RuntimeError("The packed AWQ layers require the MLU Triton kernel")
    # AutoAWQ selects a CUDA or XPU context before launching its Triton kernel.
    gemm.get_same_device_cm = lambda tensor: torch.mlu.device(tensor.device.index)
    processor = AutoProcessor.from_pretrained(directory, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        directory,
        torch_dtype=torch.float16,
        device_map=None,
        attn_implementation="sdpa",
    )
    return processor, model.eval().to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    processor, model = load(checkpoint(), "mlu:0")
    with Image.open(args.image) as image:
        print(answer(processor, model, image.convert("RGB"), args.prompt, args.seed))


if __name__ == "__main__":
    main()
