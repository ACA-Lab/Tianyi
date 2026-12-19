"""Animate a 512-square image from a 25-frame MOFA Hybrid driver clip."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download

from .runtime import align_latents, setup

setup()

from mofa_headless import Drag  # noqa: E402

from tianyi.platforms.MLU_590.mofa_video_hybrid.landmarks import (  # noqa: E402
    REPO,
    REVISION,
    LandmarkExtractor,
)

SOURCE = Path("/opt/tianyi/mofa-hybrid")
CMP = Path(
    "models/cmp/experiments/semiauto_annot/resnet50_vip+mpii_liteflow/checkpoints/ckpt_iter_42000.pth.tar"
)
SIZE = 512
FRAMES = 25


class LandmarkDrag(Drag):
    def video2landmark(self, driven_video_path, img_path, ldmk_result_dir, ldmk_render):
        return str(self.condition)


def model_assets(directory):
    snapshot = Path(
        snapshot_download(REPO, revision=REVISION, allow_patterns=["ckpts/mofa/*"])
    )
    cmp = Path(hf_hub_download(REPO, str(CMP), revision=REVISION))
    (directory / "ckpts").symlink_to(snapshot / "ckpts", target_is_directory=True)
    shutil.copytree(SOURCE / "models", directory / "models")
    destination = directory / CMP
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(cmp)


def generate(requests):
    align_latents()
    extractor = LandmarkExtractor()
    cwd = Path.cwd()
    with TemporaryDirectory() as directory:
        work = Path(directory)
        model_assets(work)
        os.chdir(work)
        try:
            model = LandmarkDrag(
                device="mlu:0", height=SIZE, width=SIZE, model_length=FRAMES
            )
            blank = np.zeros((SIZE, SIZE), dtype=np.uint8)
            transparent = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
            empty_tracks = SimpleNamespace(constructor_args={"value": []})
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
            for index, request in enumerate(requests):
                image, video, output = (
                    cwd / request[key] for key in ("image", "driver", "output")
                )
                sample = work / f"clip_{index:02d}"
                points, detected = extractor.extract(image, video, sample / "landmarks")
                if len(points) != FRAMES + 1 or not detected[:FRAMES].all():
                    raise ValueError(
                        f"Expected a valid 25-frame landmark sequence for {video}"
                    )
                model.condition = sample / "landmarks.npy"
                np.save(model.condition, points)
                mask = cv2.fillConvexPoly(
                    blank.copy(),
                    cv2.convexHull(np.rint(points[0]).astype(np.int32)),
                    255,
                )
                mask = cv2.dilate(mask, kernel)
                overlay = transparent.copy()
                overlay[mask > 0] = (0, 0, 255, 127)
                driver_path = sample / "driver.mp4"
                driver_path.symlink_to(video)
                generated = model.run(
                    str(image),
                    str(driver_path),
                    empty_tracks,
                    blank,
                    transparent,
                    mask,
                    overlay,
                    0.6,
                    1.0,
                    "sadtalker",
                )[-1]
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(generated, output)
        finally:
            os.chdir(cwd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    args = parser.parse_args()
    generate(json.loads(args.requests.read_text()))


if __name__ == "__main__":
    main()
