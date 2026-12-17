"""Build SCAIL-2 reference and driving masks with SAM2 Hiera-Large."""

import cv2
import numpy as np
from PIL import Image


def reference_mask(predictor, source):
    img = np.asarray(Image.open(source).convert("RGB"))
    h, w = img.shape[:2]
    cat = source.parent.name
    if "Upper-Body" in cat:
        ys = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    else:
        ys = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    best = None
    # Favor masks that cover multiple points down the center of the subject.
    grid = np.array(
        [[x * w, y * h] for x in [0.43, 0.50, 0.57] for y in ys], dtype=np.float32
    )
    gx = np.clip(grid[:, 0].astype(int), 0, w - 1)
    gy = np.clip(grid[:, 1].astype(int), 0, h - 1)
    for x in [0.50, 0.43, 0.57]:
        for y in ys:
            pts = np.array([[x * w, y * h]], dtype=np.float32)
            labels = np.ones((1,), dtype=np.int32)
            masks, scores, _ = predictor.predict(
                point_coords=pts, point_labels=labels, multimask_output=True
            )
            for mask, confidence in zip(masks, scores):
                mask = mask.astype(bool)
                area = float(mask.mean())
                if not 0.015 <= area <= 0.92 or not mask[int(y * h), int(x * w)]:
                    continue
                score = (
                    2.0 * mask[gy, gx].sum()
                    + float(confidence)
                    + 0.08 * (1.0 - abs(area - 0.38))
                )
                if best is None or score > best[0]:
                    best = (score, mask)
    if best is None:
        raise RuntimeError(f"no plausible multi-point reference mask: {source}")
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    rgb[best[1]] = [255, 0, 0]
    return rgb


def video_frames(video_path, out_dir, limit=81):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 16.0
    frames = []
    while len(frames) < limit:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(rgb)
        cv2.imwrite(
            str(out_dir / f"{len(frames) - 1:05d}.jpg"),
            bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), 98],
        )
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded: {video_path}")
    return frames, fps


def point_from_pose(pose_path):
    cap = cv2.VideoCapture(str(pose_path))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read pose frame: {pose_path}")
    # Published X-Dance pose maps have a black background and colored 2D skeleton.
    pix = np.max(bgr, axis=2) > 24
    yy, xx = np.where(pix)
    if len(xx) < 10:
        raise RuntimeError(f"pose map has no usable skeleton pixels: {pose_path}")
    h, w = bgr.shape[:2]
    x0, x1 = int(xx.min()), int(xx.max())
    y0, y1 = int(yy.min()), int(yy.max())
    # Use several body-center points instead of one bounding-box midpoint. The
    # latter can land between limbs or on clothing when the first pose is bent.
    points = []
    for fraction in np.linspace(0.18, 0.82, 9):
        y = int(y0 + fraction * (y1 - y0))
        band = max(2, int(0.025 * (y1 - y0)))
        hit_x = xx[np.abs(yy - y) <= band]
        if len(hit_x):
            points.append([float(np.median(hit_x)), float(y)])
    if len(points) < 3:
        points = [[(x0 + x1) / 2, (y0 + y1) / 2]]
    return np.asarray([points], dtype=np.float32), (w, h), [x0, y0, x1, y1]


def driving_mask(predictor, video, pose, directory, output):
    frames, fps = video_frames(video, directory)
    points, size, _ = point_from_pose(pose)
    height, width = frames[0].shape[:2]
    points[..., 0] *= width / size[0]
    points[..., 1] *= height / size[1]
    state = predictor.init_state(
        video_path=str(directory), offload_video_to_cpu=True, offload_state_to_cpu=True
    )
    predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=0,
        obj_id=1,
        points=points[0],
        labels=np.ones(points.shape[1], dtype=np.int32),
    )
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    try:
        for _, ids, logits in predictor.propagate_in_video(state):
            mask = (logits[list(ids).index(1), 0] > 0).cpu().numpy()
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[mask] = (0, 0, 255)
            writer.write(frame)
    finally:
        writer.release()
        predictor.reset_state(state)
    return len(frames)
