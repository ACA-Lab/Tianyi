"""Prepare the original ZoeDepth NK conditions for the COCO person split."""

from pathlib import Path

import torch
from PIL import Image
from zoedepth.models.builder import build_model
from zoedepth.utils.config import get_config
from zoedepth.utils.misc import colorize

URL = "https://github.com/isl-org/ZoeDepth/releases/download/v1.0/ZoeD_M12_NK.pt"
SHA256 = "5d26daa15d420eb2908f1f486a37cc84e7a91751b44ce4b4d104eb8e433f9813"


class ZoeDepth:
    def __init__(self, size, device="cuda"):
        self.device = torch.device(device)
        self.size = size
        cache = Path(torch.hub.get_dir()) / "checkpoints"
        cache.mkdir(parents=True, exist_ok=True)
        checkpoint = cache / "ZoeD_M12_NK.pt"
        if not checkpoint.is_file():
            torch.hub.download_url_to_file(URL, str(checkpoint), hash_prefix=SHA256)
        config = get_config(
            "zoedepth_nk", "infer", pretrained_resource=f"local::{checkpoint}"
        )
        self.model = build_model(config).eval().to(self.device)

    @torch.inference_mode()
    def __call__(self, image):
        with torch.autocast(self.device.type, dtype=torch.float16):
            depth = self.model.infer_pil(image)
        colored = Image.fromarray(colorize(depth, cmap="gray_r"))
        return colored.convert("RGB").resize(self.size, Image.Resampling.LANCZOS)
