"""Prepare the DPT-Hybrid MiDaS depth maps used by the SDXL COCO runs."""

import numpy as np
import torch
from PIL import Image
from transformers import DPTForDepthEstimation, DPTImageProcessor

REPO = "Intel/dpt-hybrid-midas"
REVISION = "fc1dad95a6337f3979a108e336932338130255a0"


class Midas:
    def __init__(self, size, device="cuda"):
        self.size = size
        self.device = torch.device(device)
        self.processor = DPTImageProcessor.from_pretrained(REPO, revision=REVISION)
        self.model = (
            DPTForDepthEstimation.from_pretrained(
                REPO, revision=REVISION, use_safetensors=False
            )
            .eval()
            .to(self.device)
        )

    @torch.inference_mode()
    def __call__(self, image):
        pixels = self.processor(images=image, return_tensors="pt").pixel_values.to(
            self.device
        )
        with torch.autocast(self.device.type, dtype=torch.float16):
            depth = self.model(pixel_values=pixels).predicted_depth
        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1), size=self.size, mode="bicubic", align_corners=False
        )
        low, high = depth.amin(), depth.amax()
        normalized = ((depth - low) / (high - low).clamp_min(1e-8)).clamp(0, 1)
        gray = (normalized[0, 0].cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(gray).convert("RGB")
