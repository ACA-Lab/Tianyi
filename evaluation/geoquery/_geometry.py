"""Build a COLMAP initializer from training RGBs and DA3 depths."""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
from colmap_loader import (
    Image,
    Point3D,
    qvec2rotmat,
    read_cameras_binary,
    write_model,
)
from PIL import Image as PILImage


def read_pose_headers(path):
    """Read camera-pose headers only; seek past each image's 2D feature records."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            image_id = struct.unpack("<i", f.read(4))[0]
            q = np.array(struct.unpack("<dddd", f.read(32)), dtype=np.float64)
            t = np.array(struct.unpack("<ddd", f.read(24)), dtype=np.float64)
            camera_id = struct.unpack("<i", f.read(4))[0]
            name = bytearray()
            while True:
                b = f.read(1)
                if b == b"\x00":
                    break
                if not b:
                    raise EOFError("truncated COLMAP image name")
                name.extend(b)
            name = bytes(name).decode("utf-8")
            n2 = struct.unpack("<Q", f.read(8))[0]
            f.seek(n2 * 24, 1)  # x,y double + point3D_id int64; never parse/use
            out[image_id] = {
                "id": image_id,
                "name": name,
                "camera_id": camera_id,
                "qvec": q,
                "tvec": t,
            }
    return out


def bilinear(a, x, y):
    h, w = a.shape
    if not np.isfinite(x + y) or x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
        return np.nan
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    dx = x - x0
    dy = y - y0
    return float(
        (1 - dx) * (1 - dy) * a[y0, x0]
        + dx * (1 - dy) * a[y0, x0 + 1]
        + (1 - dx) * dy * a[y0 + 1, x0]
        + dx * dy * a[y0 + 1, x0 + 1]
    )


def build_scene(scene, training_tracks, raw_depth, scene_out, depth_out):
    split_file = scene / "train_test_split_9.json"
    split = json.loads(split_file.read_text())
    pose_root = scene / "sparse/0"
    factor, stride = 4, 8
    pose_headers = read_pose_headers(pose_root / "images.bin")
    names = sorted(x["name"] for x in pose_headers.values())
    train_names = [names[i] for i in split["train_ids"]]
    test_names = [names[i] for i in split["test_ids"]]
    if len(train_names) != 9 or len(test_names) != 35:
        raise RuntimeError("unexpected official split cardinality")
    # Camera intrinsics and camera poses are benchmark metadata. Critically, the
    # original points3D.bin and all original 2D feature arrays are not read.
    cameras = read_cameras_binary(pose_root / "cameras.bin")
    if len(cameras) != 1:
        raise RuntimeError(f"expected shared camera intrinsics, got {len(cameras)}")
    cam = next(iter(cameras.values()))
    if cam.model != "PINHOLE":
        raise RuntimeError(f"expected PINHOLE, got {cam.model}")
    fx0, fy0, cx0, cy0 = map(float, cam.params)
    # Use actual factor-4 image dimensions, matching GeoQuery parser's scale correction.
    with PILImage.open(scene / "images_4" / train_names[0]) as sample:
        iw, ih = sample.size
    scale_w = iw / (cam.width // factor)
    scale_h = ih / (cam.height // factor)
    fx = (fx0 / factor) * scale_w
    fy = (fy0 / factor) * scale_h
    cx = (cx0 / factor) * scale_w
    cy = (cy0 / factor) * scale_h
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    raw = raw_depth
    if raw.shape[0] != 9:
        raise RuntimeError(f"expected 9 DA3 train maps, got {raw.shape}")
    raw_metric = {}
    full_metric = {}
    for i, name in enumerate(train_names):
        rgb_path = scene / "images_4" / name
        with PILImage.open(rgb_path) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        ph, pw = raw[i].shape
        # Reproduce official DA3 metric conversion: canonical depth * mean(fx,fy)/300.
        focal_x = (fx0 / factor) * (w / (cam.width // factor)) * (pw / w)
        focal_y = (fy0 / factor) * (h / (cam.height // factor)) * (ph / h)
        metric = (
            np.asarray(raw[i], dtype=np.float32)
            * float((focal_x + focal_y) / 2)
            / 300.0
        )
        raw_metric[name] = metric
        full_metric[name] = np.asarray(
            PILImage.fromarray(metric, mode="F").resize(
                (w, h), PILImage.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
    # Triangulate the frozen training matches with the official training poses.
    pose_by_name = {r["name"]: r for r in pose_headers.values()}
    camera_center = {}
    camera_c2w = {}
    for n in train_names:
        r = pose_by_name[n]
        R = qvec2rotmat(r["qvec"])
        C = -R.T @ r["tvec"]
        camera_center[n] = C
        camera_c2w[n] = R.T
    obs = []
    for matches in training_tracks:
        track = []
        for name, x, y in matches:
            if name not in train_names:
                raise ValueError(f"Scale fit references a non-training image: {name}")
            xy = np.array([x, y], dtype=np.float64)
            r = pose_by_name[name]
            R = qvec2rotmat(r["qvec"])
            t = r["tvec"]
            P = K @ np.concatenate([R, t[:, None]], axis=1)
            track.append((name, xy, P, R, t))
        o1, o2 = track
        A = []
        for name, xy, P, R, t in (o1, o2):
            u, v = xy
            A.append(u * P[2] - P[0])
            A.append(v * P[2] - P[1])
        _, _, vt = np.linalg.svd(np.asarray(A))
        Xh = vt[-1]
        if abs(Xh[3]) < 1e-12:
            continue
        X = Xh[:3] / Xh[3]
        errs = []
        ratios = []
        for name, xy, P, R, t in (o1, o2):
            z = float((R @ X + t)[2])
            proj = P @ np.r_[X, 1.0]
            xyhat = proj[:2] / proj[2]
            err = float(np.linalg.norm(xyhat - xy))
            dm = raw_metric[name]
            x = float(xy[0]) * dm.shape[1] / iw
            y = float(xy[1]) * dm.shape[0] / ih
            depth = bilinear(dm, x, y)
            if z <= 0 or not np.isfinite(depth) or depth <= 0:
                errs = []
                break
            errs.append(err)
            ratios.append(z / depth)
        if len(errs) == 2 and max(errs) <= 5.0:
            obs.extend(ratios)
    obs = np.asarray(obs, dtype=np.float64)
    if len(obs) < 20:
        raise RuntimeError(f"insufficient train-only scale correspondences: {len(obs)}")
    lo, hi = np.percentile(obs, [10, 90])
    robust = obs[(obs >= lo) & (obs <= hi)]
    scene_units_per_meter = float(np.median(robust))
    if not np.isfinite(scene_units_per_meter) or scene_units_per_meter <= 0:
        raise RuntimeError("invalid train-only metric scale")
    # Rescale all benchmark camera translations into DA3 metric units. The test
    # camera poses remain target-view metadata only; their RGB/features are discarded.
    output_images = {}
    point_records = {}
    depth_root = depth_out / "mipnerf360" / scene_out.name / "9_views" / "depth"
    depth_root.mkdir(parents=True, exist_ok=True)
    imageid_by_name = {r["name"]: r["id"] for r in pose_headers.values()}
    next_pid = 1
    for name in train_names:
        r = pose_by_name[name]
        image_id = r["id"]
        with PILImage.open(scene / "images_4" / name) as image:
            rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        d = full_metric[name]
        if d.shape != (h, w):
            raise RuntimeError(f"depth shape mismatch {name}: {d.shape} vs {(h, w)}")
        np.save(depth_root / (Path(name).stem + ".npy"), d)
        xs = np.arange(stride // 2, w, stride, dtype=np.int32)
        ys = np.arange(stride // 2, h, stride, dtype=np.int32)
        xx, yy = np.meshgrid(xs, ys)
        z = d[yy, xx]
        valid = np.isfinite(z) & (z > 0.05) & (z < 100)
        xx = xx[valid]
        yy = yy[valid]
        z = z[valid]
        camxyz = np.stack([(xx - cx) / fx * z, (yy - cy) / fy * z, z], axis=1)
        R_c2w = camera_c2w[name]
        C_m = camera_center[name] / scene_units_per_meter
        world = camxyz @ R_c2w.T + C_m[None, :]
        colors = rgb[yy, xx].astype(np.uint8)
        ids = np.arange(next_pid, next_pid + len(world), dtype=np.int64)
        xys = np.stack([xx * factor, yy * factor], axis=1).astype(np.float64)
        output_images[image_id] = Image(
            image_id,
            r["qvec"],
            r["tvec"] / scene_units_per_meter,
            r["camera_id"],
            name,
            xys,
            ids,
        )
        for j, (pid, xyz, col) in enumerate(zip(ids, world, colors)):
            point_records[int(pid)] = Point3D(
                int(pid),
                xyz.astype(np.float64),
                col.astype(np.uint8),
                0.0,
                np.array([image_id], dtype=np.int32),
                np.array([j], dtype=np.int32),
            )
        next_pid += len(world)
    # Keep all camera names/order so the official 9/35 split indices remain exact.
    # Nonselected train-pool and heldout image entries contain pose metadata only;
    # no 2D observations or point tracks from those frames are retained.
    for r in pose_headers.values():
        if r["id"] in output_images:
            continue
        output_images[r["id"]] = Image(
            r["id"],
            r["qvec"],
            r["tvec"] / scene_units_per_meter,
            r["camera_id"],
            r["name"],
            np.empty((0, 2), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
        )
    train_track_count = sum(
        len(output_images[imageid_by_name[n]].point3D_ids) for n in train_names
    )
    heldout_track_count = sum(
        len(output_images[imageid_by_name[n]].point3D_ids) for n in test_names
    )
    if heldout_track_count != 0:
        raise RuntimeError("heldout image tracks must be empty")
    if train_track_count != len(point_records):
        raise RuntimeError(
            f"train point-track mismatch: {train_track_count} image tracks vs {len(point_records)} points"
        )
    sparse_out = scene_out / "sparse/0"
    sparse_out.mkdir(parents=True, exist_ok=True)
    write_model(cameras, output_images, point_records, sparse_out, ext=".bin")
    (scene_out / "images_4").symlink_to(scene / "images_4", target_is_directory=True)
    (scene_out / split_file.name).write_text(split_file.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("depth", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("depth_root", type=Path)
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("kitchen.json").read_text())
    build_scene(
        args.scene,
        manifest["train_tracks"],
        np.load(args.depth),
        args.prepared,
        args.depth_root,
    )


if __name__ == "__main__":
    main()
