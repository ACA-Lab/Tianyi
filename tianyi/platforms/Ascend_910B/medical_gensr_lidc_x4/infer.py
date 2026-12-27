"""Restore a grayscale CT slice at 4× resolution on Ascend 910B."""

import json
from pathlib import Path

import cv2
import numpy as np
import spandrel
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.sr_cli import main
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3] / "models/medical_gensr_lidc_x4/config.json"
    )
    checkpoint = json.loads(config.read_text())["checkpoint"]
    state = torch.load(
        hf_hub_download(**checkpoint), map_location="cpu", weights_only=True
    )
    network = spandrel.ModelLoader().load_from_state_dict(state["params_ema"])
    return network.model.eval().half().to("npu:0")


@torch.inference_mode()
def upscale(model, image):
    pixels = np.asarray(image.convert("L").convert("RGB"), dtype=np.float32) / 255
    inputs = torch.from_numpy(pixels.transpose(2, 0, 1)[None]).half().to("npu:0")
    rgb = model(inputs)[0].float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return Image.fromarray((gray * 255).round().astype(np.uint8))


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
