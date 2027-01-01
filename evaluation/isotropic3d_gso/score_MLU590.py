"""Read RGB frames from the MLU590 turntable with imageio-ffmpeg."""

from contextlib import closing

import imageio_ffmpeg
from PIL import Image

from evaluation.isotropic3d_gso.score import FRAME_INDICES, main


def extract_frames(video):
    frames = []
    with closing(imageio_ffmpeg.read_frames(str(video), pix_fmt="rgb24")) as reader:
        metadata = next(reader)
        size = metadata["size"]
        if size != (512, 512) or abs(metadata["fps"] - 30) > 0.001:
            raise ValueError("Expected a 512 × 512 turntable at 30 fps")
        count = 0
        for count, raw in enumerate(reader, 1):
            if count - 1 in FRAME_INDICES:
                frames.append(Image.frombytes("RGB", size, raw))
        if count != 120:
            raise ValueError(f"Expected 120 frames in {video}, got {count}")
    return frames


if __name__ == "__main__":
    main(device="cpu", read_frames=extract_frames)
