"""Transfer a material between two images with Qwen Edit 2509 on MetaX C500."""

from copy import deepcopy
from pathlib import Path

import torch
from torchvision.transforms import InterpolationMode

from tianyi.models import qwen_edit_lora as qwen
from tianyi.models.image_to_image import run_cli


def enable_antialias(processor):
    resize = processor.resize

    def resize_image(image, size, interpolation=None, antialias=True, **kwargs):
        # Use the tensor bicubic kernel for both uint8 reference images.
        if (
            image.device.type == "cpu"
            and image.dtype == torch.uint8
            and interpolation == InterpolationMode.BICUBIC
            and antialias
            and not kwargs
        ):
            return torch.nn.functional.interpolate(
                image,
                size=(size.height, size.width),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        return resize(
            image, size, interpolation=interpolation, antialias=antialias, **kwargs
        )

    processor.resize = resize_image


def load_pipeline(config):
    pipe = qwen._load_base(qwen.QwenImageEditPlusPipeline, qwen.EDIT_2509)
    name = config["adapter_name"]
    qwen._load_adapter(pipe, config["lora"], name)
    pipe.set_adapters([name], adapter_weights=[config["adapter_weight"]])
    enable_antialias(pipe.processor.image_processor)

    block = pipe.vae.encoder.down_blocks[0]
    fp32_block = deepcopy(block).float().cuda()
    pipe.enable_sequential_cpu_offload()
    forward = block.forward

    def encode(x, feat_cache=None, feat_idx=None):
        # Keep the native BF16 strides and advance the two convolution caches once.
        if feat_cache is None:
            output = forward(x)
            values = fp32_block(x.float())
        else:
            start = feat_idx[0]
            output = forward(x, feat_cache.copy(), feat_idx.copy())
            values = fp32_block(x.float(), feat_cache, feat_idx)
            for index in range(start, feat_idx[0]):
                feat_cache[index] = feat_cache[index].bfloat16()
        return output.copy_(values)

    block.forward = encode
    return pipe


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_2509_material_transfer/config.json"
    )
    run_cli(load_pipeline, qwen.edit_rgb_pair, config, __doc__, image_count=2)
