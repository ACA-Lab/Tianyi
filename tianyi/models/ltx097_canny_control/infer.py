"""Generate a video from a reference image and its static Canny control."""

import subprocess
from pathlib import Path

from tianyi.models.ltx_iclora_control import crop_reference, run_control_workflow


def prepare_canny_clips(requests, folder, config, *, ffmpeg="ffmpeg"):
    controls = []
    for index, request in enumerate(requests):
        reference = folder / f"reference-{index:03d}.jpg"
        crop_reference(request["image"]).save(reference, quality=95)
        clip = reference.with_suffix(".mp4")
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-loop",
                "1",
                "-i",
                reference,
                "-vf",
                "fps=24",
                "-frames:v",
                "17",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                clip,
            ],
            check=True,
        )
        controls.append((reference, clip))
    return controls


if __name__ == "__main__":
    run_control_workflow(Path(__file__).resolve().parent, __doc__, prepare_canny_clips)
