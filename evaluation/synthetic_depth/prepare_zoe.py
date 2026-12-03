"""Annotate the authored RGB scenes with the ZoeDepth N checkpoint."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from zoedepth.models.zoedepth.zoedepth_v1 import ZoeDepth
from zoedepth.utils.config import get_config

from evaluation.synthetic_depth.prepare import SCENES, prepare, render_scene


def load_zoe():
    checkpoint = hf_hub_download(
        "lllyasviel/Annotators",
        filename="ZoeD_M12_N.pt",
        revision="982e7edaec38759d914a963c48c4726685de7d96",
    )
    config = get_config("zoedepth", "infer", pretrained_resource=None)
    model = ZoeDepth.build_from_config(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    # MiDaS computes these fixed indices when it builds its attention layers.
    keys = model.state_dict().keys()
    state = {
        key: value
        for key, value in state.items()
        if key in keys or not key.endswith(".relative_position_index")
    }
    model.load_state_dict(state)
    model.device = torch.device("cuda:0")
    return model.to(model.device).eval()


def render_rgb(scene, colors):
    shapes = (
        (kind, geometry, tuple(color))
        for (kind, geometry, _), color in zip(scene["shapes"], colors, strict=True)
    )
    return render_scene(shapes, "RGB", (232, 235, 238))


@torch.inference_mode()
def annotate(output):
    prepare(output, condition="zoe_depth", first_seed=1775)
    model = load_zoe()
    palette = json.loads(Path(__file__).with_name("rgb_colors.json").read_text())
    conditions = output / "conditions"
    for scene in json.loads(SCENES.read_text()):
        scene_id = scene["id"]
        rgb = render_rgb(scene, palette[scene_id])
        rgb.save(conditions / f"{scene_id}_rgb.png")
        image = torch.from_numpy(np.array(rgb)).to(model.device, dtype=torch.float32)
        image = (image / 255).permute(2, 0, 1).unsqueeze(0)
        depth = model.infer(image)[0, 0].float().cpu().numpy()
        low, high = map(float, np.percentile(depth, [2, 85]))
        if not np.isfinite(depth).all() or high <= low:
            raise ValueError(f"Invalid ZoeDepth output for {scene_id}")
        scaled = (1 - (depth - low) / (high - low)) * 255
        Image.fromarray(scaled.clip(0, 255).astype(np.uint8)).save(
            conditions / f"{scene_id}_zoe_depth.png"
        )


if __name__ == "__main__":
    annotate(Path("/outputs"))
