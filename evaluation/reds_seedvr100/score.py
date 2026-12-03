"""Score the frozen 100 pairs in FFmpeg's planar RGB format."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from statistics import mean

PATTERNS = {"psnr": r"psnr_avg:([0-9.]+|inf)", "ssim": r"All:([0-9.]+)"}


def aggregate(values):
    if len(values) != 100:
        raise ValueError(f"Expected 100 scored frames, found {len(values)}")
    sequences = [mean(values[start : start + 10]) for start in range(0, 100, 10)]
    return {"per_sequence": sequences, "macro_mean": mean(sequences)}


def frame_scores(log, metric):
    return [float(value) for value in re.findall(PATTERNS[metric], log.read_text())]


def score(output):
    summary = {}
    for role in ("restored", "bicubic"):
        summary[role] = {}
        for metric in PATTERNS:
            stats = output / f"{role}_{metric}.log"
            filters = f"[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]{metric}=stats_file={stats.name}"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-framerate",
                    "1",
                    "-start_number",
                    "0",
                    "-i",
                    Path(role) / "sample_%03d.png",
                    "-framerate",
                    "1",
                    "-start_number",
                    "0",
                    "-i",
                    "reference/sample_%03d.png",
                    "-frames:v",
                    "100",
                    "-filter_complex",
                    filters,
                    "-f",
                    "null",
                    "-",
                ],
                cwd=output,
                check=True,
            )
            summary[role][metric] = aggregate(frame_scores(stats, metric))
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    score(parser.parse_args().output)


if __name__ == "__main__":
    main()
