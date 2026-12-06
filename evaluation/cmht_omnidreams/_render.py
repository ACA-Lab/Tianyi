"""Render CMHT box conditions with the archived Ludus camera and actor tracks."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from ludus_renderer._ops import (
    CAMERA_TYPE_REGULAR,
    CubePool,
    FThetaCamera,
    LudusCudaTimestampedContext,
    TimestampedScene,
)
from PIL import Image
from scipy.spatial.transform import Rotation

DEVICE = "cuda:0"
WORLD_TO_CAMERA = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
COLORS = {
    "Car": (0, 46, 136, 126, 206, 255),
    "Truck": (204, 55, 0, 255, 192, 64),
    "Pedestrian": (148, 0, 62, 255, 124, 171),
    "Cyclist": (0, 80, 66, 102, 208, 198),
    "Other": (53, 26, 20, 166, 136, 125),
}
CLASS_NAMES = {
    "Van": "Car",
    "Bus": "Truck",
    "LongVehicle": "Truck",
    "Bicycle": "Cyclist",
    "Bicyclist": "Cyclist",
}


def tensor(values, dtype):
    return torch.from_numpy(np.asarray(values).copy()).to(device=DEVICE, dtype=dtype)


def camera_from_calibration(calibration):
    intrinsic = np.asarray(calibration["intrinsic"], dtype=np.float64).reshape(3, 3)
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2] - 8
    corners = np.array([[u - cx, v - cy] for u in (0, 1279) for v in (0, 703)])
    radius = np.sqrt((corners[:, 0] * fy / fx) ** 2 + corners[:, 1] ** 2)
    max_angle = float(np.arctan2(radius.max(), fy))
    angles = np.linspace(0, max_angle, 8192, dtype=np.float64)
    design = np.stack([angles**power for power in range(1, 6)], axis=1)
    coefficients = np.linalg.lstsq(design, fy * np.tan(angles), rcond=None)[0]
    return FThetaCamera(
        principal_point=tensor([cx, cy], torch.float32),
        image_size=tensor([1280, 704], torch.float32),
        fw_poly=tensor([0.0, *coefficients], torch.float32),
        max_ray_angle=max_angle,
        linear_distortion=tensor([[fx / fy, 0], [0, 1]], torch.float32),
        depth_max=200.0,
    )


def interpolate(first, second, fraction):
    lhs, rhs = first["psr"], second["psr"]
    pose = {
        field: {
            axis: (1 - fraction) * float(lhs[field][axis])
            + fraction * float(rhs[field][axis])
            for axis in "xyz"
        }
        for field in ("position", "scale")
    }
    yaw = float(lhs["rotation"]["z"])
    delta = float(rhs["rotation"]["z"]) - yaw
    pose["rotation"] = {
        "z": yaw + fraction * math.atan2(math.sin(delta), math.cos(delta))
    }
    return {"obj_id": first["obj_id"], "obj_type": first["obj_type"], "psr": pose}


def project_tracks(labels, source_times, timestamps, extrinsic):
    frames = []
    for timestamp in timestamps:
        high = int(np.searchsorted(source_times, timestamp))
        if source_times[high] == timestamp:
            states = labels[high].values()
        else:
            low = high - 1
            fraction = (timestamp - source_times[low]) / (
                source_times[high] - source_times[low]
            )
            states = (
                interpolate(labels[low][key], labels[high][key], fraction)
                for key in labels[low].keys() & labels[high].keys()
            )
        frame = {}
        for box in states:
            pose = box["psr"]
            xyz = np.array([pose["position"][axis] for axis in "xyz"], dtype=np.float64)
            position = extrinsic[:3, :3] @ xyz + extrinsic[:3, 3]
            if position[2] <= 0.25 or not np.isfinite(position).all():
                continue
            yaw = float(pose["rotation"]["z"])
            cosine, sine = math.cos(yaw), math.sin(yaw)
            rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
            quaternion = Rotation.from_matrix(
                WORLD_TO_CAMERA @ extrinsic[:3, :3] @ rotation
            ).as_quat()
            label = box["obj_type"]
            color = COLORS.get(CLASS_NAMES.get(label, label), COLORS["Other"])
            frame[str(box["obj_id"])] = (
                (WORLD_TO_CAMERA @ position).astype(np.float32),
                quaternion.astype(np.float32),
                np.array([pose["scale"][axis] for axis in "xyz"], dtype=np.float32),
                [channel / 255 for channel in color],
            )
        frames.append(frame)
    return frames


def cube_pool(frames, timestamps):
    positions, rotations, scales, times, offsets, colors = [], [], [], [], [], []

    # Split each track at missing observations rather than interpolating through gaps.
    for track_id in sorted(set().union(*(frame.keys() for frame in frames))):
        active = False
        for timestamp, frame in zip(timestamps, frames, strict=True):
            if track_id in frame:
                position, rotation, scale, color = frame[track_id]
                if not active:
                    scales.append(scale)
                    colors.append(color)
                positions.append(position)
                rotations.append(rotation)
                times.append(timestamp)
                active = True
            elif active:
                offsets.append(len(times))
                active = False
        if active:
            offsets.append(len(times))
    return CubePool(
        tensor(timestamps, torch.int64),
        tensor(offsets, torch.int32),
        tensor(times, torch.int64),
        tensor(positions, torch.float32),
        tensor(rotations, torch.float32),
        tensor(scales, torch.float32),
        tensor(colors, torch.float32),
        prim_type_id=5,
        render_flags=1,
    )


def render(source, start, output):
    source = Path(source)
    output = Path(output)
    calibration = json.loads((source / "calib/camera/front.json").read_text())
    camera_times = np.array(
        [
            int(row)
            for row in (source / "camera/front/timestamp.txt").read_text().splitlines()
        ],
        dtype=np.int64,
    )
    source_times = camera_times[start : start + 11] * 1000
    timestamps = source_times[0] + np.rint(np.arange(29) * 1e6 / 30).astype(np.int64)
    if np.any(np.diff(source_times) <= 0) or timestamps[-1] > source_times[-1]:
        raise ValueError(f"CMHT window {start} does not cover all requested frames")
    labels = []
    for index in range(start, start + 11):
        boxes = json.loads((source / "label" / f"{index:08d}.json").read_text())
        labels.append({str(box["obj_id"]): box for box in boxes})
    extrinsic = np.asarray(calibration["extrinsic"], dtype=np.float64).reshape(4, 4)
    frames = project_tracks(labels, source_times, timestamps, extrinsic)

    renderer = LudusCudaTimestampedContext(device=torch.device(DEVICE))
    renderer.set_depth_scaling(True)
    renderer.set_msaa_samples(4)
    renderer.set_max_tessellation_levels(cube=0)
    renderer.upload_cameras([camera_from_calibration(calibration)])
    renderer.upload_scene(
        TimestampedScene(polyline_pools=[], polygon_pools=[], cube_pools=[])
    )
    scene = renderer.upload_scene(
        TimestampedScene(
            polyline_pools=[],
            polygon_pools=[],
            cube_pools=[cube_pool(frames, timestamps)],
        )
    )
    colors = renderer.render(
        torch.full((29,), scene, dtype=torch.int32, device=DEVICE),
        torch.zeros(29, dtype=torch.int32, device=DEVICE),
        tensor(timestamps, torch.int64),
        torch.full((29,), CAMERA_TYPE_REGULAR, dtype=torch.int32, device=DEVICE),
        torch.eye(4, dtype=torch.float32, device=DEVICE).repeat(29, 1, 1),
        resolution=(704, 1280),
    )
    if renderer.needs_vflip:
        colors = colors.flip(1)
    condition = output / "condition"
    condition.mkdir(parents=True, exist_ok=True)
    for index, pixels in enumerate(colors.cpu().numpy()):
        Image.fromarray(pixels).convert("RGB").save(
            condition / f"condition_{index:03d}.png"
        )
    with Image.open(source / "camera/front" / f"{start:08d}.png") as frame:
        frame.convert("RGB").crop((0, 8, 1280, 712)).save(output / "initial_rgb.png")
