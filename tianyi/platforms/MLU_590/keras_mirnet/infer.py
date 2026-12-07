"""Enhance low-light RGB images with Keras MIRNet on MLU590."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from onnx2torch import convert
from PIL import Image
from torch import nn

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).parents[3] / "models" / "keras_mirnet" / "config.json"
DEVICE = "mlu:0"


class HalfPixelNearest(nn.Module):
    def forward(self, image, roi=None, scales=None, sizes=None):
        height, width = image.shape[-2:]
        if sizes is not None and sizes.numel():
            target_h, target_w = sizes[-2:].tolist()
        else:
            scale_h, scale_w = scales[-2:].tolist()
            target_h, target_w = int(height * scale_h), int(width * scale_w)
        rows = torch.arange(target_h, device=image.device, dtype=torch.float32)
        cols = torch.arange(target_w, device=image.device, dtype=torch.float32)
        # TensorFlow's nearest resize rounds half-pixel source coordinates down.
        rows = torch.div((rows + 0.5) * height, target_h, rounding_mode="floor").long()
        cols = torch.div((cols + 0.5) * width, target_w, rounding_mode="floor").long()
        return image.index_select(2, rows).index_select(3, cols)


def load_pipeline(config):
    snapshot = snapshot_download(**config["snapshot"])
    with TemporaryDirectory() as directory:
        path = Path(directory) / "mirnet.onnx"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tianyi.platforms.MLU_590.keras_mirnet.export",
                snapshot,
                path,
            ],
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "TF_NUM_INTEROP_THREADS": "1",
                "TF_NUM_INTRAOP_THREADS": "1",
            },
            check=True,
        )
        graph = onnx.load(path)

    for node in graph.graph.node:
        attrs = {attribute.name: attribute for attribute in node.attribute}
        if node.op_type == "Conv" and "auto_pad" in attrs:
            padding = attrs["auto_pad"]
            if padding.s == b"SAME_UPPER":
                if list(attrs["strides"].ints) != [1, 1]:
                    raise ValueError(
                        f"Unexpected MIRNet convolution stride for {node.name}"
                    )
                kernel = attrs["kernel_shape"].ints
                dilation = attrs["dilations"].ints if "dilations" in attrs else (1, 1)
                total = [(size - 1) * rate for size, rate in zip(kernel, dilation)]
                before = [value // 2 for value in total]
                after = [value - lead for value, lead in zip(total, before)]
                node.attribute.remove(padding)
                node.attribute.append(
                    onnx.helper.make_attribute("pads", before + after)
                )
        elif node.op_type == "Resize":
            mode = attrs["coordinate_transformation_mode"]
            if mode.s != b"tf_half_pixel_for_nn" or attrs["mode"].s != b"nearest":
                raise ValueError(f"Unexpected MIRNet resize attributes for {node.name}")
            mode.s = b"asymmetric"
    model = convert(graph).eval()
    for name, module in model.named_children():
        if type(module).__name__ == "OnnxResize":
            setattr(model, name, HalfPixelNearest())

    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return model.to(DEVICE)


@torch.inference_mode()
def enhance(model, pixels):
    image = torch.from_numpy((pixels / 255.0)[None]).to(DEVICE)
    return model(image)[0].cpu().numpy()


def edit(model, request, sampling):
    with Image.open(request["image"]) as source:
        pixels = np.asarray(source.convert("RGB"), dtype=np.float32)
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(
        (np.clip(enhance(model, pixels), 0, 1) * 255).astype(np.uint8)
    ).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__, prompt_required=False)
