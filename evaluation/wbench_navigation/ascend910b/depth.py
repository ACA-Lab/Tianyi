"""Depth Anything and UniDepth inputs for the MegaSAM tracker."""

import json

import cv2
import numpy as np
import torch
from depth_anything.dpt import DPT_DINOv2
from depth_anything.util.transform import NormalizeImage, PrepareForNet, Resize
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms import Compose
from unidepth.models import UniDepthV2

UNIDEPTH = (
    "huggingface/hub/models--lpiccinelli--unidepth-v2-vitl14/snapshots/"
    "1d0d3c52f60b5164629d279bb9a7546458e6dcc4"
)


class DepthEstimator:
    def __init__(self, weights, device="npu"):
        self.device = device
        self.mono = DPT_DINOv2(encoder="vitl", localhub=True).to(device)
        self.mono.load_state_dict(
            torch.load(
                weights / "depth_anything_vitl14.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        self.mono.eval()
        self.transform = Compose(
            [
                Resize(
                    width=768,
                    height=768,
                    resize_target=False,
                    keep_aspect_ratio=True,
                    ensure_multiple_of=14,
                    resize_method="upper_bound",
                    image_interpolation_method=cv2.INTER_CUBIC,
                ),
                NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                PrepareForNet(),
            ]
        )

        snapshot = weights / UNIDEPTH
        self.metric = UniDepthV2(json.loads((snapshot / "config.json").read_text()))
        self.metric.load_state_dict(load_file(snapshot / "model.safetensors"))
        self.metric.eval().to(device)

    def relative_depth(self, path):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB) / 255.0
        tensor = torch.from_numpy(self.transform({"image": image})["image"])
        depth = self.mono(tensor.unsqueeze(0).to(self.device))
        depth = torch.nn.functional.interpolate(
            depth[None], image.shape[:2], mode="bilinear", align_corners=False
        )
        return depth[0, 0].cpu().numpy().astype(np.float32)

    def metric_depth(self, path):
        with Image.open(path) as image:
            rgb = np.array(image)[..., :3]
        height, width = rgb.shape[:2]
        scale = 640 / max(height, width)
        size = round(width * scale), round(height * scale)
        rgb = cv2.resize(rgb, size)
        predictions = self.metric.infer(torch.from_numpy(rgb).permute(2, 0, 1))
        depth = predictions["depth"][0, 0].cpu().numpy()
        focal = predictions["intrinsics"][0, 0, 0].cpu().numpy()
        fov = np.rad2deg(2 * np.arctan(depth.shape[-1] / (2 * focal)))
        return depth.astype(np.float32), fov

    @torch.no_grad()
    def __call__(self, frames):
        work = frames.parents[1]
        mono = work / "mono" / frames.name
        metric = work / "metric" / frames.name
        mono.mkdir(parents=True)
        metric.mkdir(parents=True)
        images = sorted(frames.glob("*.jpg"))
        for path in images:
            np.save(mono / f"{path.stem}.npy", self.relative_depth(path))
        for path in images:
            depth, fov = self.metric_depth(path)
            np.savez(metric / f"{path.stem}.npz", depth=depth, fov=fov)
