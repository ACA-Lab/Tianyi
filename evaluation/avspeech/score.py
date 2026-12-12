"""Compare V-Express clips with the corresponding AVSpeech face crops."""

import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def read_frames(path):
    reader = cv2.VideoCapture(str(path))
    frames = []
    try:
        if reader.get(cv2.CAP_PROP_FPS) != 20:
            raise ValueError(f"Expected a 20 fps clip at {path}")
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        reader.release()
    if len(frames) != 24 or any(f.shape != (512, 512, 3) for f in frames):
        raise ValueError(f"Expected 24 frames of 512 × 512 pixels at {path}")
    return frames


def score_pair(reference, prediction):
    # The original scorer decodes an H.264 intermediate after changing the frame rate.
    with TemporaryDirectory() as temp:
        aligned = Path(temp) / "aligned.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(reference),
                "-vf",
                "fps=20.000000000",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(aligned),
            ],
            check=True,
        )
        frames = read_frames(aligned)
    ssim, psnr = [], []
    for target, frame in zip(frames, read_frames(prediction)):
        ssim.append(
            float(structural_similarity(target, frame, data_range=255, channel_axis=2))
        )
        error = np.mean((frame.astype(np.float32) - target.astype(np.float32)) ** 2)
        psnr.append(10 * math.log10(255**2 / float(error)) if error else math.inf)
    return {"ssim": ssim, "psnr_db": psnr}


def main():
    root = Path("/outputs")
    clips = {}
    for index in range(1, 16):
        name = f"AVS{index:02d}"
        reference = root / "inputs" / name / "target_facecrop_30fps.mp4"
        clips[name] = score_pair(reference, root / "videos" / f"{name}.mp4")
    metrics = {
        key: float(np.mean([np.mean(item[key]) for item in clips.values()]))
        for key in ("ssim", "psnr_db")
    }
    (root / "metrics.json").write_text(
        json.dumps({**metrics, "clips": clips}, indent=2) + "\n"
    )
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
