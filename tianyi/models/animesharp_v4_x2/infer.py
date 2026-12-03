"""Upscale an image with the AnimeSharp V4 Fast RCAN PixelUnshuffle checkpoint."""

from pathlib import Path

import folder_paths
import numpy as np
import torch
from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel, UpscaleModelLoader
from PIL import Image

from tianyi.models.spandrel_sr import checkpoint, main


def load_model():
    path = checkpoint(Path(__file__).with_name("config.json"))
    folder_paths.add_model_folder_path("upscale_models", str(path.parent))
    return UpscaleModelLoader.execute(path.name).result[0]


@torch.inference_mode()
def upscale(model, image):
    pixels = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255)
    result = ImageUpscaleWithModel.execute(model, pixels.unsqueeze(0)).result[0]
    array = result[0].float().cpu().numpy()
    return Image.fromarray((array * 255).round().clip(0, 255).astype(np.uint8))


if __name__ == "__main__":
    main(load_model, upscale)
