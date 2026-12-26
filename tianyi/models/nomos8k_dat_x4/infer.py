"""Upscale an RGB photograph with the Nomos8k 4× Dual Aggregation Transformer."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

from tianyi.models.sr_cli import main


def download_model():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    return hf_hub_download(**config["checkpoint"])


def load_model():
    from basicsr.archs.dat_arch import DAT

    net = DAT(
        upscale=4,
        img_size=64,
        in_chans=3,
        img_range=1.0,
        split_size=[8, 32],
        depth=[6] * 6,
        embed_dim=180,
        num_heads=[6] * 6,
        expansion_factor=4,
        resi_connection="1conv",
    )
    net.load_state_dict(load_file(download_model()))
    return net.cuda().eval()


@torch.inference_mode()
def upscale(net, image):
    x = (
        torch.from_numpy(np.asarray(image.convert("RGB")).copy())
        .permute(2, 0, 1)[None]
        .float()
        .div_(255)
        .cuda()
    )
    rgb = net(x)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((rgb * 255).round().astype(np.uint8))


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
