"""Create the archived first-16-frame scoring copy from each native SAT video."""

import json
import subprocess
from pathlib import Path

OUTPUT = Path("/outputs")


def trim(native, output, ffmpeg="ffmpeg"):
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-i",
            native,
            "-vf",
            "trim=start_frame=0:end_frame=16,setpts=PTS-STARTPTS",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "16",
            "-movflags",
            "+faststart",
            output,
        ],
        check=True,
    )


def main():
    videos = OUTPUT / "videos"
    videos.mkdir(exist_ok=True)
    for line in (OUTPUT / "requests.jsonl").read_text().splitlines():
        native = Path(json.loads(line)["output"])
        frames = subprocess.check_output(
            [
                "/usr/bin/ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "csv=p=0",
                native,
            ],
            text=True,
        ).strip()
        if frames != "20":
            raise ValueError(f"{native.name} has {frames} native frames, expected 20")
        trim(native, videos / native.name)


if __name__ == "__main__":
    main()
