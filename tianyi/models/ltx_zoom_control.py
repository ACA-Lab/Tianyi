"""Create the 17-frame zoom guides used by image-conditioned LTX LoRAs."""

import subprocess


def write_zoom_control(source, output, *, ffmpeg=("ffmpeg",), encoder_options=()):
    filters = (
        "scale=576:320:force_original_aspect_ratio=increase,crop=576:320,"
        "zoompan=z=1+0.002*on:x=(iw-iw/zoom)/2:y=(ih-ih/zoom)/2:d=1:s=576x320:fps=24"
    )
    subprocess.run(
        [
            *ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-framerate",
            "24",
            "-i",
            str(source),
            "-vf",
            filters,
            "-frames:v",
            "17",
            "-an",
            "-c:v",
            "libx264",
            *encoder_options,
            "-pix_fmt",
            "yuv420p",
            str(output),
        ],
        check=True,
    )
