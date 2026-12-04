"""Load the native Wan shards and export Wan-Alpha's RGB and opacity decodes."""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import comfy.model_management
import comfy.sd
import comfy.utils
import folder_paths
import numpy as np
import torch
from nodes import VAEDecode
from PIL import Image, ImageDraw


class WanAlphaBase:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders"

    def load(self):
        weights = {}
        for index in range(1, 7):
            filename = f"diffusion_pytorch_model-{index:05d}-of-00006.safetensors"
            path = folder_paths.get_full_path_or_raise("diffusion_models", filename)
            weights.update(comfy.utils.load_torch_file(path, safe_load=True))
        return (
            comfy.sd.load_diffusion_model_state_dict(
                weights, model_options={"dtype": torch.float16}
            ),
        )


class WanAlphaDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "latent"

    def decode(self, samples, vae):
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        return VAEDecode().decode(vae, samples)


class WanAlphaSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images_rgb": ("IMAGE",),
                "images_alpha": ("IMAGE",),
                "filename_prefix": ("STRING",),
                "fps": ("FLOAT", {"default": 16.0, "min": 1}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    CATEGORY = "image/animation"
    OUTPUT_NODE = True

    def save(self, images_rgb, images_alpha, filename_prefix, fps):
        _, height, width, _ = images_rgb.shape
        directory, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), width, height
        )
        directory = Path(directory)
        stem = f"{name}_{counter:05d}"
        preview = f"{stem}.webp"
        frames = f"{stem}.zip"
        checker = Image.new("RGB", (width, height), (140, 140, 140))
        draw = ImageDraw.Draw(checker)
        for x in range(0, width, 30):
            for y in range(0, height, 30):
                if (x + y) // 30 % 2 == 0:
                    draw.rectangle((x, y, x + 30, y + 30), fill=(113, 113, 113))
        background = np.asarray(checker)
        clips = []
        with ZipFile(directory / frames, "w", ZIP_DEFLATED) as archive:
            for index, (rgb, alpha) in enumerate(
                zip(images_rgb, images_alpha, strict=True)
            ):
                pixels = np.clip(255 * rgb.cpu().numpy(), 0, 255)
                opacity = alpha.cpu().numpy()
                opacity = np.clip(
                    (opacity[..., :1] + opacity[..., 1:2] + opacity[..., 2:3]) / 3, 0, 1
                )
                composite = pixels * opacity + background * (1 - opacity)
                clips.append(Image.fromarray(composite.astype(np.uint8)))
                rgba = np.concatenate([pixels, opacity * 255], axis=-1).astype(np.uint8)
                with BytesIO() as buffer:
                    Image.fromarray(rgba).save(buffer, format="PNG")
                    archive.writestr(f"img_{index:03d}.png", buffer.getvalue())
        clips[0].save(
            directory / preview,
            save_all=True,
            append_images=clips[1:],
            duration=int(1000 / fps),
            lossless=True,
            quality=80,
            method=4,
        )
        return {
            "ui": {
                "images": [
                    {"filename": file, "subfolder": subfolder, "type": "output"}
                    for file in (preview, frames)
                ]
            }
        }


NODE_CLASS_MAPPINGS = {
    "WanAlphaBase": WanAlphaBase,
    "WanAlphaDecode": WanAlphaDecode,
    "WanAlphaSave": WanAlphaSave,
}
