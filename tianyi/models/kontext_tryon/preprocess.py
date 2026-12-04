"""Build the author reference from a VITON-HD person, mask and garment."""

import numpy as np
import torch
from comfy.utils import common_upscale
from comfy_extras.nodes_mask import ImageCompositeMasked
from layerstyle.py.color_image_v2 import ColorImageV2
from layerstyle.py.crop_by_mask import CropByMask
from layerstyle.py.image_blend_advance_v2 import ImageBlendAdvanceV2
from layerstyle.py.image_scale_by_aspect_ratio_v2 import ImageScaleByAspectRatioV2
from layerstyle.py.imagefunc import image2mask, pil2tensor, tensor2pil
from PIL import Image
from torch.nn.functional import interpolate
from torchvision import transforms
from transformers import AutoModelForSemanticSegmentation

GARMENT_LABELS = (4, 5, 6, 7, 8)
SEGFORMER_INPUT = transforms.Compose(
    [
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


class ReferencePreprocessor:
    def __init__(self, checkpoint):
        self.segmenter = AutoModelForSemanticSegmentation.from_pretrained(
            checkpoint
        ).eval()
        self.scaler = ImageScaleByAspectRatioV2()
        self.cropper = CropByMask()
        self.blender = ImageBlendAdvanceV2()
        self.color = ColorImageV2()
        self.compositor = ImageCompositeMasked()

    def garment_mask(self, garment):
        pixels = SEGFORMER_INPUT(garment).unsqueeze(0)
        logits = self.segmenter(pixels).logits
        labels = interpolate(
            logits,
            size=(garment.height, garment.width),
            mode="bilinear",
            align_corners=False,
        ).argmax(dim=1)[0]
        selected = torch.isin(labels, torch.tensor(GARMENT_LABELS))
        return Image.fromarray(selected.numpy().astype(np.uint8) * 255)

    def compose(self, person, mask, garment, garment_mask):
        person, mask = self.scaler.image_scale_by_aspect_ratio(
            aspect_ratio="original",
            proportional_width=1,
            proportional_height=1,
            fit="letterbox",
            method="lanczos",
            round_to_multiple="16",
            scale_to_side="longest",
            scale_to_length=1024,
            background_color="#000000",
            image=pil2tensor(person),
            mask=image2mask(mask),
        )[:2]
        mask = (mask.reshape((-1, *mask.shape[-2:])) > 20 / 255).to(torch.float32)
        garment_mask = (image2mask(garment_mask) > 20 / 255).to(torch.float32)
        crop = self.cropper.crop_by_mask
        _, _, (x1, y1, x2, y2), *_ = crop(
            person, mask, False, "min_bounding_rect", 0, 0, 0, 0
        )
        cloth, cloth_mask, *_ = crop(
            pil2tensor(garment), garment_mask, False, "min_bounding_rect", 0, 0, 0, 0
        )
        _, height, width, _ = person.shape
        overlay, overlay_mask, *_ = self.blender.image_blend_advance_v2(
            background_image=person,
            layer_image=cloth,
            layer_mask=cloth_mask,
            invert_mask=False,
            blend_mode="normal",
            opacity=100,
            x_percent=(x1 + (x2 - x1) / 2) * 100 / width,
            y_percent=(y1 + (y2 - y1) / 2) * 100 / height,
            mirror="None",
            scale=(y2 - y1) / cloth.shape[1],
            aspect_ratio=1,
            rotate=0,
            transform_method="lanczos",
            anti_aliasing=0,
        )
        white = self.color.color_image_v2(
            "custom", 512, 512, "#FFFFFF", size_as=overlay
        )[0]
        garment_layout = self.compositor.composite(
            white, overlay, 0, 0, False, overlay_mask
        )[0]
        person_context = self.compositor.composite(
            person, torch.ones_like(person), 0, 0, True, mask
        )[0]
        garment_layout = common_upscale(
            garment_layout.movedim(-1, 1), width, height, "lanczos", "disabled"
        ).movedim(1, -1)
        reference = tensor2pil(
            torch.cat([garment_layout, person_context], dim=2)
        ).convert("RGB")
        return reference, width, height

    @torch.inference_mode()
    def prepare(self, person, mask, garment):
        return self.compose(person, mask, garment, self.garment_mask(garment))
