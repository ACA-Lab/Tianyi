"""Score the 15 paired AVSpeech videos with framewise RGB SSIM and PSNR."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from evaluation.v_express_avspeech.prepare import FIXTURES, decode


def score_case(prediction, target, aligned):
    capture = cv2.VideoCapture(str(prediction))
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if (fps, count) != (20.0, 24):
        raise ValueError(
            f"{prediction.name}: expected 24 frames at 20 FPS, got {count} at {fps:g} FPS"
        )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            target,
            "-vf",
            "fps=20",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            aligned,
        ],
        check=True,
    )
    predictions, targets = list(decode(prediction)), list(decode(aligned))
    if len(predictions) != count or len(targets) != count:
        raise ValueError(
            f"{prediction.name}: decoded {len(predictions)} predictions and {len(targets)} targets"
        )
    ssims, psnrs = [], []
    for pred, gt in zip(predictions, targets):
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        ssims.append(
            float(structural_similarity(gt, pred, data_range=255, channel_axis=2))
        )
        mse = float(np.square(pred.astype(np.float32) - gt.astype(np.float32)).mean())
        psnrs.append(float(10 * np.log10(255.0**2 / mse)) if mse else float("inf"))
    return {
        "sample": prediction.stem,
        "ssim_per_frame": ssims,
        "psnr_db_per_frame": psnrs,
        "mean_ssim": fmean(ssims),
        "mean_psnr_db": fmean(psnrs),
    }


def score(output):
    cases = json.loads(FIXTURES.read_text())
    with TemporaryDirectory(prefix="v-express-score-") as directory:
        aligned = Path(directory) / "aligned.mp4"
        results = [
            score_case(
                output / "videos" / f"{row['id']}.mp4",
                output / "processed" / row["id"] / "target_facecrop_30fps.mp4",
                aligned,
            )
            for row in cases
        ]
    result = {
        "completed_video_count": len(results),
        "macro_mean_ssim": fmean(row["mean_ssim"] for row in results),
        "macro_mean_psnr_db": fmean(row["mean_psnr_db"] for row in results),
        "video_results": results,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"SSIM {result['macro_mean_ssim']:.12f}; PSNR {result['macro_mean_psnr_db']:.9f} dB"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    score(args.output_dir)


if __name__ == "__main__":
    main()
