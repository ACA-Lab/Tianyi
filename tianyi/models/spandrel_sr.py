"""Image reconstruction with native Spandrel checkpoints."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from spandrel import ModelLoader

from tianyi.models.sr_cli import main as main


def checkpoint(config):
    return Path(hf_hub_download(**json.loads(config.read_text())["checkpoint"]))


def load(config, *, raw_network=False, device="cuda"):
    descriptor = ModelLoader().load_from_file(checkpoint(config))
    net = descriptor.model if raw_network else descriptor
    return net.eval().to(device)


@torch.inference_mode()
def upscale(net, image, *, device="cuda"):
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device)
    output = net(tensor)[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
    return Image.fromarray((output * 255).round().astype(np.uint8))
