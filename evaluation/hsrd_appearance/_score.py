"""Measure foreground appearance in CLIP image space on the HSRD pair."""

import argparse
import json
import os
from pathlib import Path

CLIP = {
    "repo_id": "openai/clip-vit-large-patch14",
    "revision": "32bd64288804d66eefd0ccbe215aa642df71cc41",
}


def crop_foreground(path, model, transform, output, *, device="cuda:0"):
    import cv2
    import numpy as np
    from PIL import Image

    image = Image.open(path).convert("RGB")
    rgb = np.asarray(image)
    probability = (
        model(transform(image).unsqueeze(0).to(device))[-1]
        .sigmoid()[0]
        .squeeze(0)
        .float()
        .cpu()
        .numpy()
    )
    mask = cv2.resize(probability, image.size, interpolation=cv2.INTER_LINEAR) >= 0.30
    y, x = np.where(mask)
    if not len(x):
        raise ValueError(f"BiRefNet found no foreground in {path}")
    box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    roi = rgb[box].copy()
    roi[~mask[box]] = 255
    h, w = roi.shape[:2]
    side = max(h, w)
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    canvas[top : top + h, left : left + w] = roi
    crop = Image.fromarray(canvas)
    crop.save(output / f"{path.stem}_foreground.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(output / f"{path.stem}_mask.png")
    return crop


def score(ply, output, source, *, device="cuda:0", render_views=None):
    import torch
    from huggingface_hub import snapshot_download
    from torchvision import transforms
    from transformers import CLIPImageProcessor, CLIPModel

    from evaluation.hsrd_appearance._render import VIEWS, render

    output, source, ply = output.resolve(), source.resolve(), ply.resolve()
    os.chdir(source)
    from engine.BiRefNet.models.birefnet import BiRefNet
    from engine.BiRefNet.utils import check_state_dict

    (render_views or render)(ply, output / "views")
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.set_float32_matmul_precision("highest")
    snapshot = snapshot_download(
        **CLIP,
        allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"],
    )
    encoder = (
        CLIPModel.from_pretrained(snapshot, local_files_only=True).to(device).eval()
    )
    processor = CLIPImageProcessor.from_pretrained(snapshot, local_files_only=True)
    foreground = BiRefNet(bb_pretrained=False)
    state = torch.load(
        source / "pretrained_models/BiRefNet-general-epoch_244.pth",
        map_location="cpu",
        weights_only=True,
    )
    foreground.load_state_dict(check_state_dict(state))
    foreground.to(device).eval()
    transform = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    paths = [
        output / "inputs" / "HSR0027-Body-004-Square.jpg",
        output / "inputs" / "front_ymax.png",
        *(output / "views" / f"{name}.png" for name in VIEWS),
    ]
    crops = output / "crops"
    crops.mkdir(exist_ok=True)
    with torch.inference_mode():
        images = [
            crop_foreground(path, foreground, transform, crops, device=device)
            for path in paths
        ]
        values = encoder.get_image_features(
            pixel_values=processor(images=images, return_tensors="pt").pixel_values.to(
                device
            )
        )
        values = getattr(values, "pooler_output", values)
        features = torch.nn.functional.normalize(values.float(), dim=-1)
        by_view = {
            name: float(torch.dot(vec, features[0]).cpu())
            for name, vec in zip(["input", *VIEWS], features[1:])
        }
    return {
        "subjects": 1,
        "primary_front_clip_cosine": by_view["front"],
        "cosine_vs_body004": by_view,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = score(args.ply, args.output, Path(os.environ["LHM_SOURCE"]))
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
