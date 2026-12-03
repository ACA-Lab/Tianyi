"""Compute per-frame RGB PSNR and SSIM against synthetic directional targets."""

import argparse
import json
import math
from itertools import zip_longest
from pathlib import Path

import av
import numpy as np
from skimage.metrics import structural_similarity


def frames(path):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if (stream.width, stream.height, stream.base_rate) != (1280, 704, 24):
            raise ValueError(f"{path} must be 1280 × 704 at 24 fps")
        for i, frame in enumerate(video.decode(stream)):
            if abs(float(frame.pts * frame.time_base) - i / 24) > 0.002:
                raise ValueError(f"{path} has a timestamp mismatch at frame {i}")
            yield frame.to_ndarray(format="rgb24").astype(np.float64)


def score_pair(path, target):
    psnr, ssim = [], []

    for ref, pred in zip_longest(frames(target), frames(path)):
        if ref is None or pred is None:
            raise ValueError(f"Frame count mismatch for {path} and {target}")
        mse = np.mean((ref - pred) ** 2)
        psnr.append(10 * math.log10(255**2 / mse) if mse else math.inf)
        ssim.append(
            float(
                structural_similarity(
                    ref,
                    pred,
                    channel_axis=2,
                    data_range=255,
                    gaussian_weights=False,
                    win_size=7,
                    K1=0.01,
                    K2=0.03,
                )
            )
        )
    if len(psnr) != 33:
        raise ValueError(f"Expected 33 frames, got {len(psnr)}")
    return {"psnr_db": sum(psnr) / len(psnr), "ssim": sum(ssim) / len(ssim)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    rows = json.loads((output / "cases.json").read_text())
    for row in rows:
        folder = output / row["sequence"]
        for name, method in (("source", "baseline"), ("relit", "generated")):
            row[method] = score_pair(folder / f"{name}.mp4", folder / "target.mp4")
    means = {
        method: {
            key: sum(row[method][key] for row in rows) / len(rows)
            for key in ("psnr_db", "ssim")
        }
        for method in ("baseline", "generated")
    }
    (output / "metrics.json").write_text(
        json.dumps({"clips": rows, "macro_mean": means}, indent=2) + "\n"
    )
    print(json.dumps(means))


if __name__ == "__main__":
    main()
