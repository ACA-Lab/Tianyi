"""Derive the SDXL depth condition from the reference image with DPT Hybrid MiDaS."""

import torch
from PIL import Image
from torch.nn.functional import interpolate
from transformers import DPTForDepthEstimation, DPTImageProcessor

from tianyi.models.diffusers_img2img import sample_image


class MidasDepth:
    def __init__(self, source, *, device="cuda:0", **model_options):
        self.device = device
        self.processor = DPTImageProcessor.from_pretrained(**source)
        self.model = (
            DPTForDepthEstimation.from_pretrained(
                **source, use_safetensors=False, **model_options
            )
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def __call__(self, reference):
        inputs = self.processor(images=reference, return_tensors="pt").to(self.device)
        depth = self.model(**inputs).predicted_depth
        depth = interpolate(
            depth.unsqueeze(1), size=(512, 512), mode="bicubic", align_corners=False
        )[0, 0]
        low, high = float(depth.min()), float(depth.max())
        if high <= low:
            raise ValueError("The reference image produced a constant depth map")
        pixels = (
            (((depth - low) / (high - low)) * 255).clamp(0, 255).byte().cpu().numpy()
        )
        return Image.fromarray(pixels).convert("RGB")


def generate(components, request, sampling, *, generator_device):
    pipe, estimate_depth = components
    with Image.open(request["image"]) as reference:
        condition = estimate_depth(reference.convert("RGB"))
    sample_image(pipe, request, sampling, condition, generator_device=generator_device)
