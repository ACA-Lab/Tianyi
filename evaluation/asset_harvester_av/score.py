"""Render a Gaussian asset at its three held-out poses and score PSNR."""

import argparse
import json
from pathlib import Path


def score(ply, reference, output_dir, *, device="cuda"):
    import numpy as np
    import torch
    from benchmark.utils import (
        align_rendered_to_gt_masks,
        load_ply,
        render_from_cameras,
    )
    from PIL import Image

    camera = json.loads((reference / "camera.json").read_text())
    frames = camera["frame_filenames"]
    if len(frames) != 3:
        raise ValueError("The archived protocol requires three held-out views.")

    masks = [
        np.asarray(Image.open(reference / name).convert("L"))
        for name in camera["mask_filenames"]
    ]
    gaussians = load_ply(str(ply)).to(device)
    background = (0.5, 0.5, 0.5)
    with torch.inference_mode():
        rendered, alpha = render_from_cameras(
            gaussians,
            cam_poses=np.asarray(camera["normalized_cam_positions"]).reshape(3, 3),
            dists=np.asarray(camera["cam_dists"]).reshape(3),
            fovs=np.asarray(camera["cam_fovs"]).reshape(3),
            lwh=np.asarray(camera["object_lwh"]).reshape(3),
            output_size=512,
            bg_color=background,
        )
        rendered, _ = align_rendered_to_gt_masks(
            rendered, alpha, masks, 512, border_rgb=(128, 128, 128)
        )

    comparisons = output_dir / "score_outputs"
    comparisons.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (frame, mask, prediction) in enumerate(
        zip(frames, masks, rendered, strict=True)
    ):
        rgb = np.asarray(Image.open(reference / frame).convert("RGB"), dtype=np.float32)
        opacity = mask.astype(np.float32)[..., None] / 255.0
        gray = np.asarray(background, dtype=np.float32) * 255.0
        target = (rgb * opacity + gray * (1 - opacity)).clip(0, 255).astype(np.uint8)
        target_tensor = (
            torch.from_numpy(target).float().permute(2, 0, 1).to(prediction.device)
            / 255
        )
        prediction = prediction.clamp(0, 1)
        error = (prediction - target_tensor).square()
        foreground = torch.from_numpy(mask > 127).to(prediction.device)
        mse = error.mean().item()
        foreground_mse = error[:, foreground].mean().item()
        if not (
            np.isfinite(mse)
            and mse > 0
            and np.isfinite(foreground_mse)
            and foreground_mse > 0
        ):
            raise ValueError(f"Invalid PSNR inputs for {frame}")
        rows.append(
            {
                "view": frame,
                "psnr_db": float(-10 * np.log10(mse)),
                "mse": mse,
                "foreground_psnr_db": float(-10 * np.log10(foreground_mse)),
            }
        )
        predicted_rgb = (
            (prediction.cpu().permute(1, 2, 0).numpy() * 255)
            .clip(0, 255)
            .astype(np.uint8)
        )
        Image.fromarray(np.concatenate([target, predicted_rgb], axis=1)).save(
            comparisons / f"compare_{index:02}.png"
        )

    return {
        "mean_psnr_db": float(np.mean([row["psnr_db"] for row in rows])),
        "foreground_mean_psnr_db": float(
            np.mean([row["foreground_psnr_db"] for row in rows])
        ),
        "per_view": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device == "cpu":
        import torch

        torch.set_num_threads(2)
    result = score(args.ply, args.reference, args.output_dir, device=args.device)
    text = json.dumps(result, indent=2) + "\n"
    (args.output_dir / "metrics.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
