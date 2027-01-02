"""Extract the C500 turntable views with FFmpeg."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from evaluation.isotropic3d_gso.score import FRAME_INDICES, main


def extract_frames(video):
    count = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            video,
        ],
        text=True,
    ).strip()
    if count != "120":
        raise ValueError(f"Expected 120 frames in {video}, got {count}")

    select = "+".join(f"eq(n\\,{index})" for index in FRAME_INDICES)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                video,
                "-vf",
                f"select={select}",
                "-vsync",
                "0",
                folder / "frame_%02d.png",
            ],
            check=True,
        )
        paths = sorted(folder.glob("frame_*.png"))
        if len(paths) != len(FRAME_INDICES):
            raise ValueError(f"Expected {len(FRAME_INDICES)} PNGs, got {len(paths)}")
        frames = []
        for path in paths:
            with Image.open(path) as image:
                frames.append(image.convert("RGB"))
        return frames


if __name__ == "__main__":
    main(
        device="cpu",
        read_frames=extract_frames,
        weights_url="https://download.pytorch.org/models/inception_v3_google-1a9a5a14.pth",
    )
