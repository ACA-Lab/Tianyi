"""Reconstruct the fixed CO3D scenes and score the registered camera poses."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.co3d_pose.data import scenes
from evaluation.co3d_vggsfm.score import VIEW_NAMES, score_scene
from tianyi.platforms.MLU_590.vggsfm.infer import load_runner, reconstruct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    output = parser.parse_args().output_dir
    pending = sorted(scenes(output))
    inputs = output / "inputs"
    runner = load_runner(inputs / pending[0][0])
    results = []
    for name, views, annotations in pending:
        scene = inputs / name
        images = scene / "images"
        images.mkdir(parents=True, exist_ok=True)
        for entry, image in zip(VIEW_NAMES, views, strict=True):
            link = images / entry
            if not link.is_symlink():
                link.symlink_to(image.resolve())
        target = output / "reconstructions" / name
        reconstruct(runner, scene, target)
        results.append(score_scene(name, target / "sparse", annotations))

    valid = [row for row in results if row["auc30"] is not None]
    metrics = {
        "scene_count": len(results),
        "valid_scene_count": len(valid),
        "incomplete_scene_count": len(results) - len(valid),
        "pair_count": sum(row["pairs"] for row in valid),
        "auc30_equal_scene_mean": float(np.mean([row["auc30"] for row in valid]))
        if valid
        else None,
        "scenes": results,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["auc30_equal_scene_mean"])


if __name__ == "__main__":
    main()
