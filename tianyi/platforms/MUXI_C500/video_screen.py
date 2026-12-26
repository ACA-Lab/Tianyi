"""Check each generated frame before publishing a clip."""

import cv2
import torch
from diffusers.pipelines.stable_diffusion.safety_checker import (
    StableDiffusionSafetyChecker,
)
from PIL import Image
from transformers import CLIPImageProcessor


class VideoScreen:
    def __init__(self):
        self.processor = CLIPImageProcessor()
        self.model = StableDiffusionSafetyChecker.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
            subfolder="safety_checker",
            use_safetensors=True,
        ).eval()

    @torch.inference_mode()
    def check(self, path, *, expected_frames):
        capture = cv2.VideoCapture(str(path))
        frames = []
        count = 0
        try:
            while True:
                ok, frame = capture.read()
                if ok:
                    frames.append(Image.fromarray(frame[:, :, ::-1]))
                if frames and (len(frames) == 12 or not ok):
                    pixels = self.processor(
                        images=frames, return_tensors="pt"
                    ).pixel_values
                    _, flags = self.model.forward_onnx(
                        pixels, torch.zeros(len(frames), 1)
                    )
                    if flags.any():
                        raise RuntimeError(
                            f"Safety check flagged frame {count + flags.nonzero()[0].item()}"
                        )
                    count += len(frames)
                    frames.clear()
                if not ok:
                    break
        finally:
            capture.release()
        if count != expected_frames:
            raise ValueError(
                f"Expected {expected_frames} video frames, decoded {count}"
            )
