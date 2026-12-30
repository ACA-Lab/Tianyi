"""Score the 12 future frames in each archived Open-H comparison."""

import argparse
import json
import math
import shutil
import statistics
import subprocess
from fractions import Fraction
from pathlib import Path

FIXTURES = Path(__file__).with_name("fixtures.json")
GRAPH = (
    "[0:v]select='gte(n,1)',split=2[a][b];"
    "[a]crop=512:288:0:0[gt];[b]crop=512:288:512:0[pred];[gt][pred]"
)


def comparison_format(video):
    if shutil.which("ffprobe") is None:
        import av

        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            return (
                stream.width,
                stream.height,
                stream.frames,
                stream.base_rate,
                stream.pix_fmt,
            )

    info = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate,pix_fmt",
            "-of",
            "json",
            str(video),
        ],
        text=True,
    )
    (stream,) = json.loads(info)["streams"]
    return (
        stream["width"],
        stream["height"],
        int(stream["nb_frames"]),
        Fraction(stream["r_frame_rate"]),
        stream["pix_fmt"],
    )


def verify_comparison(video):
    observed = comparison_format(video)
    if observed != (1024, 288, 13, 10, "yuv420p"):
        raise ValueError(f"Unexpected Open-H comparison format for {video}: {observed}")


def scores(video, kind, keys):
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-filter_complex",
            f"{GRAPH}{kind}=stats_file=-",
            "-f",
            "null",
            "-",
        ],
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    lines = [
        dict(field.split(":", 1) for field in line.split() if ":" in field)
        for line in result.stdout.splitlines()
    ]
    if len(lines) != 12:
        raise ValueError(f"Expected 12 future frames from {video}, got {len(lines)}")
    return [[float(line[key]) for line in lines] for key in keys]


def evaluate(comparisons, episodes):
    rows = []
    ssim_samples, psnr_samples, mse_samples = [], [], []
    for episode in episodes:
        video = comparisons / f"episode_{episode:04d}.mp4"
        verify_comparison(video)
        (ssim,) = scores(video, "ssim", ["All"])
        psnr, mse = scores(video, "psnr", ["psnr_avg", "mse_avg"])
        ssim_samples.extend(ssim)
        psnr_samples.extend(psnr)
        mse_samples.extend(mse)
        rows.append(
            {
                "episode_id": episode,
                "mean_ssim_all": statistics.mean(ssim),
                "mean_psnr_db": statistics.mean(psnr),
            }
        )
    return {
        "mean_ssim_all": statistics.mean(ssim_samples),
        "mean_frame_psnr_db": statistics.mean(psnr_samples),
        "aggregate_psnr_db": 10 * math.log10(255**2 / statistics.mean(mse_samples)),
        "future_frames": len(ssim_samples),
        "episodes": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    episodes = json.loads(FIXTURES.read_text())["episode_ids"]
    result = evaluate(args.comparisons, episodes)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["mean_ssim_all"])


if __name__ == "__main__":
    main()
