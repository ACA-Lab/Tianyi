"""Score the Obscura Remova output against the bottom panel of the author demo."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from urllib.request import urlopen

DEMO_URL = "https://huggingface.co/WepeNerd/Obscura_Remova/resolve/907f5d25e0b1d8fcc15936a064fd85b4609e7d2b/examples/1.mp4"
DEMO_HASH = "b00547df86692f8c6dee2fba4c852c6f71beaf87c754f73e0b258471763c1920"
WIDTH, HEIGHT, FRAMES = 1280, 736, 97


def download(work):
    work.mkdir(parents=True, exist_ok=True)
    path = work / "demo.mp4"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == DEMO_HASH:
        return
    with urlopen(DEMO_URL, timeout=60) as response:
        contents = response.read()
    if hashlib.sha256(contents).hexdigest() != DEMO_HASH:
        raise ValueError(
            "The author demo checksum differs from the evaluation fixture."
        )
    path.write_bytes(contents)


def prepare(work):
    from PIL import Image

    from tianyi.models.video_frames import decode_frames

    guides = work / "guide"
    guides.mkdir(exist_ok=True)
    frames = decode_frames(
        work / "demo.mp4", WIDTH, HEIGHT, f"crop={WIDTH}:{HEIGHT}:0:0"
    )
    for index, frame in zip(range(FRAMES), frames, strict=True):
        Image.fromarray(frame).save(guides / f"guide_{index:03}.png")


def score(work):
    import numpy as np

    from tianyi.models.video_frames import decode_frames, video_stream

    generated = work / "generated.mp4"
    metadata = video_stream(generated)
    size = metadata["width"], metadata["height"]
    if size != (WIDTH, HEIGHT) or Fraction(metadata["avg_frame_rate"]) != 25:
        raise ValueError("Generated output must be 1280×736 at 25 fps.")
    output = decode_frames(generated, WIDTH, HEIGHT, "null")
    reference = decode_frames(
        work / "demo.mp4", WIDTH, HEIGHT, f"crop={WIDTH}:{HEIGHT}:0:{HEIGHT}"
    )
    squared_sum, absolute_sum = 0, 0
    frame_psnr = []
    for _, a, b in zip(range(FRAMES), output, reference, strict=True):
        delta = a.astype(np.int16) - b.astype(np.int16)
        squared = np.square(delta, dtype=np.int32)
        squared_sum += int(squared.sum())
        absolute_sum += int(np.abs(delta).sum())
        mse = float(squared.mean())
        frame_psnr.append(10 * math.log10(255.0**2 / mse) if mse else math.inf)
    elements = FRAMES * WIDTH * HEIGHT * 3
    return {
        "frames_compared": FRAMES,
        "resolution": [WIDTH, HEIGHT],
        "global_psnr_db": 10 * math.log10(255.0**2 / (squared_sum / elements))
        if squared_sum
        else math.inf,
        "mean_frame_psnr_db": float(np.mean(frame_psnr)),
        "frame_psnr_min_db": min(frame_psnr),
        "frame_psnr_p05_db": float(np.percentile(frame_psnr, 5)),
        "global_mae_rgb_0_255": absolute_sum / elements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "prepare", "score"])
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "download":
        download(args.work_dir)
    elif args.command == "prepare":
        prepare(args.work_dir)
    else:
        result = json.dumps(score(args.work_dir), indent=2)
        (args.work_dir / "metrics.json").write_text(result + "\n")
        print(result)


if __name__ == "__main__":
    main()
