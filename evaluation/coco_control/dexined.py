"""Extract BIPED DexiNed soft edges and measure their spatial agreement."""

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from tianyi_dexined.model import DexiNed

from evaluation.lanczos import fit_square

from .edge_f1 import tolerant_f1


class DexiNedEdges:
    def __init__(self, device="cuda:0"):
        self.device = device
        checkpoint = hf_hub_download(
            "kornia/dexined",
            revision="49f77dcd38b6d3612bc762390e27792e9898d6e1",
            filename="DexiNed_BIPED_10.pth",
        )
        self.model = DexiNed().eval().to(self.device)
        self.model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )

    @torch.inference_mode()
    def detect(self, image):
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR).astype(np.float32)
        bgr = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
        bgr -= np.array([103.939, 116.779, 123.68], dtype=np.float32)
        tensor = torch.from_numpy(bgr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        logits = self.model(tensor)[-1][0, 0]
        return (255.0 * logits.sigmoid()).clamp(0, 255).byte().cpu().numpy()

    def make_condition(self, image, _seed):
        return Image.fromarray(self.detect(fit_square(image, 512)))

    def score(self, condition, generated):
        return tolerant_f1(
            np.asarray(condition.convert("L")) >= 128, self.detect(generated) >= 128
        )
