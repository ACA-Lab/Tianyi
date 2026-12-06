"""Score LGM renderings on the 30 held-out Google Scanned Objects views."""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]


def evaluate():
    import numpy as np
    import torch
    from PIL import Image

    from evaluation.gso_lgm._raster import render_view, vertices_from_activated
    from evaluation.gso_lgm.evaluate import FIXTURES, prepare_views, projection
    from evaluation.gso_registered_data import rendering_archive
    from tianyi.models.lgm.infer import camera_pose, generate, load_model
    from tianyi.platforms.MLU_590.lgm.infer import DEVICE

    output = Path("/outputs")
    model = load_model(DEVICE)
    options = model[1]
    matrix = projection(options, DEVICE)
    size = options.output_size
    fov = math.tan(math.radians(options.fovy) / 2)
    scores = []
    cache = Path(torch.hub.get_dir()).parent / "gso"
    fixtures = json.loads(FIXTURES.read_text())
    with ZipFile(rendering_archive(cache)) as archive:
        for index, row in enumerate(fixtures):
            directory = output / f"{index:02d}"
            views, poses, depth = prepare_views(archive, row, directory)
            gaussians, transform = generate(
                model, views[:4], poses[:4], directory / "scene.ply", DEVICE
            )
            pose = transform @ camera_pose(poses[4], options.cam_radius, DEVICE)
            pose[:3, 1:3] *= -1
            view = torch.inverse(pose).transpose(0, 1).cpu().numpy()
            view_proj = (torch.from_numpy(view).to(DEVICE) @ matrix).cpu().numpy()
            values = gaussians[0].detach().float().cpu().numpy()
            image, _, _ = render_view(
                vertices_from_activated(values),
                view,
                view_proj,
                size,
                fov,
                colors_precomputed=values[:, 11:14],
            )
            with Image.open(views[4]) as source:
                target = source.convert("RGB").resize(
                    (size, size), Image.Resampling.LANCZOS
                )
            with Image.open(depth) as source:
                mask = np.asarray(source) > 0
            if mask.shape != (size, size):
                mask = (
                    np.asarray(
                        Image.fromarray(mask.astype(np.uint8) * 255).resize(
                            (size, size), Image.Resampling.NEAREST
                        )
                    )
                    > 0
                )
            mse = np.square(image - np.asarray(target, dtype=np.float32) / 255)[
                mask
            ].mean()
            psnr = -10 * math.log10(max(float(mse), 1e-12))
            scores.append(
                {
                    "object_key": row["object_key"],
                    "psnr_db": psnr,
                    "foreground_pixels": int(mask.sum()),
                }
            )
            rgb = (np.clip(image, 0, 1) * 255).round().astype(np.uint8)
            Image.fromarray(rgb).save(directory / "heldout.png")
    metrics = {
        "metric": "GSO30 foreground PSNR (dB)",
        "value": sum(row["psnr_db"] for row in scores) / len(scores),
        "objects": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lgm",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--lgm",
            "-c",
            "from evaluation.gso_lgm.evaluate_MLU590 import evaluate; evaluate()",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
