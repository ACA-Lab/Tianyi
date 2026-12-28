"""Score RGB PSNR and depth AbsRel after 2× RGB-D super-resolution."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt

from evaluation.eth3d_scene_depth.data import scenes


def conditions(path, reference):
    with Image.open(path) as image:
        width, height = image.size
        left = (width - height) // 2
        rgb = image.convert("RGB").crop((left, 0, left + height, height))
    depth = reference[:, left : left + height]
    valid = np.isfinite(depth) & (depth > 0) & (depth <= 20)
    nearest = distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    filled = np.uint16(np.clip(depth[tuple(nearest)] / 20, 0, 1) * 65535)
    depth_hr = Image.fromarray(filled).resize((512, 512), Image.Resampling.NEAREST)
    rgb_hr = rgb.resize((512, 512), Image.Resampling.BICUBIC)
    gt = Image.fromarray(np.where(valid, depth, 0).astype(np.float32)).resize(
        (512, 512), Image.Resampling.NEAREST
    )
    mask = Image.fromarray(np.uint8(valid) * 255).resize(
        (512, 512), Image.Resampling.NEAREST
    )
    return (
        rgb_hr.resize((256, 256), Image.Resampling.BICUBIC),
        depth_hr.resize((256, 256), Image.Resampling.NEAREST),
        rgb_hr,
        np.asarray(gt),
        np.asarray(mask) > 0,
    )


def measure(rgb, depth, rgb_target, depth_target, valid):
    reference = np.asarray(rgb_target, dtype=np.float64) / 255
    predicted = np.asarray(rgb, dtype=np.float64) / 255
    mse = float(np.mean((reference - predicted) ** 2))
    meters = np.asarray(depth, dtype=np.float64) * 20 / 65535
    absrel = float(
        np.mean(np.abs(meters[valid] - depth_target[valid]) / depth_target[valid])
    )
    return {
        "rgb_psnr_db": -10 * math.log10(mse) if mse else math.inf,
        "depth_absrel": absrel,
        "valid_depth_pixels": int(valid.sum()),
    }


def main(load=None):
    from tianyi.models.ldm3d_sr.infer import load_model, upscale

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ldm3d_sr"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = (load or load_model)()
    rows = []
    for scene, views in scenes(args.output_dir / "inputs"):
        location = "indoor" if scene in ("office", "electro", "kicker") else "outdoor"
        prompt = f"a high quality photograph of an {location} scene"
        for path, target in views:
            pos = len(rows)
            rgb, depth, rgb_gt, depth_gt, valid = conditions(path, target)
            out_rgb, out_depth = upscale(model, rgb, depth, prompt, 42 + pos)
            out_rgb.save(args.output_dir / f"{pos:02d}_rgb.png")
            out_depth.save(args.output_dir / f"{pos:02d}_depth.png")
            rows.append(
                {
                    "position": pos,
                    "scene": scene,
                    **measure(out_rgb, out_depth, rgb_gt, depth_gt, valid),
                }
            )
    means = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("rgb_psnr_db", "depth_absrel")
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps({**means, "per_sample": rows}, indent=2) + "\n"
    )
    print(json.dumps(means))


if __name__ == "__main__":
    main()
