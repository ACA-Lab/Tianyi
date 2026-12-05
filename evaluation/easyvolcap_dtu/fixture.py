"""Build the archived four-camera EasyVolcap scene from public DTU files."""

import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from remotezip import RemoteZip

from evaluation.dtu_training import fetch_dataset

MANIFEST = Path(__file__).with_name("fixture.json")
DEPTH_ZIP = "https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/cascade-stereo/CasMVSNet/dtu_data/dtu_train_hr/Depths_raw.zip"


def read_mask(payload):
    with io.BytesIO(payload) as pfm:
        pfm.readline()
        pfm.readline()
        pfm.readline()
        depth = np.frombuffer(pfm.read(), dtype="<f4").reshape(1200, 1600)
    valid = (np.flipud(depth) > 0).astype(np.uint8) * 255
    return cv2.resize(valid, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)[
        44:-44, 80:-80
    ]


def write_image(scene, kind, index, image, digest):
    path = scene / kind / f"{index:06d}" / "000000.jpg"
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 100])
    if not ok or hashlib.sha256(data.tobytes()).hexdigest() != digest:
        raise ValueError(f"Derived DTU fixture changed: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())


def matrix(stream, key, values):
    content = ", ".join(f"{value:.10f}" for value in values.flat)
    stream.write(
        f"{key}: !!opencv-matrix\n  rows: {values.shape[0]}\n  cols: {values.shape[1]}\n"
        f"  dt: d\n  data: [{content}]\n"
    )


def prepare(output):
    spec = json.loads(MANIFEST.read_text())
    files = {
        row[kind]: row[f"{kind}_sha256"]
        for row in spec["views"]
        for kind in ("image", "camera")
    }
    assets = output / "assets"
    fetch_dataset(spec["dataset"], files, assets)
    scene = output / "scan103_target_23"
    scene.mkdir(exist_ok=True)
    with (
        RemoteZip(DEPTH_ZIP, timeout=90) as depths,
        (scene / "intri.yml").open("w") as intrinsics,
        (scene / "extri.yml").open("w") as extrinsics,
    ):
        header = "%YAML:1.0\n---\nnames:\n" + "".join(
            f'  - "{i:06d}"\n' for i in range(len(spec["views"]))
        )
        intrinsics.write(header)
        extrinsics.write(header)
        for index, row in enumerate(spec["views"]):
            image = cv2.imread(str(assets / row["image"]))
            write_image(scene, "images", index, image, row["jpeg_sha256"])
            pfm = depths.read(f"Depths/scan103/depth_map_{row['view']:04d}.pfm")
            if hashlib.sha256(pfm).hexdigest() != row["depth_sha256"]:
                raise ValueError(f"Unexpected depth for DTU view {row['view']}")
            write_image(scene, "masks", index, read_mask(pfm), row["mask_sha256"])
            lines = (assets / row["camera"]).read_text().splitlines()
            ext = np.fromstring(
                " ".join(lines[1:5]), dtype=np.float64, sep=" "
            ).reshape(4, 4)
            intrinsic = np.fromstring(
                " ".join(lines[7:10]), dtype=np.float64, sep=" "
            ).reshape(3, 3)
            intrinsic[:2] *= 4
            ext[:3, 3] /= 200
            key = f"{index:06d}"
            matrix(intrinsics, f"K_{key}", intrinsic)
            height, width = image.shape[:2]
            intrinsics.write(f"H_{key}: {height:.10f}\nW_{key}: {width:.10f}\n")
            matrix(intrinsics, f"D_{key}", np.zeros((5, 1)))
            rotation = ext[:3, :3]
            matrix(extrinsics, f"R_{key}", cv2.Rodrigues(rotation)[0])
            matrix(extrinsics, f"Rot_{key}", rotation)
            matrix(extrinsics, f"T_{key}", ext[:3, 3:4])


if __name__ == "__main__":
    prepare(Path("/outputs"))
