"""Upscale a 64 × 64 RGB patch with APISR on MLU590."""

import json
from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.sr_cli import main
from tianyi.platforms.MLU_590.apisr_grl_gan_x4_onnx.graph import OnnxGraph

MODEL = Path(__file__).resolve().parents[3] / "models/apisr_grl_gan_x4_onnx"
DEVICE = torch.device("mlu:0")


def load_model():
    config = json.loads((MODEL / "config.json").read_text())
    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    return OnnxGraph(Path(hf_hub_download(**config["checkpoint"])), DEVICE)


@torch.inference_mode()
def upscale(model, image):
    if image.size != (64, 64):
        raise ValueError("The exported APISR graph takes a 64 × 64 image")
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]))
    output = model(tensor.to(DEVICE))[0].permute(1, 2, 0).float().cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("APISR produced a non-finite pixel")
    return Image.fromarray(np.rint(np.clip(output, 0, 1) * 255).astype(np.uint8))


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
