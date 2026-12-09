"""Measure RGB PSNR and Gaussian SSIM on matched DAVIS output frames."""

import argparse
import json
from pathlib import Path

import av
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from evaluation.davis_video_restoration.data import prepare_cases
from tianyi.models.ltx_restoration import restore


def read_frames(path):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if (stream.width, stream.height) != (576, 320):
            raise ValueError(f"{path} has size {stream.width} × {stream.height}")
        if (
            stream.base_rate != 24
            or not stream.average_rate
            or abs(stream.average_rate - 24) > 0.2
        ):
            raise ValueError(f"{path} is outside the recorded 24 fps mux tolerance")
        return [frame.to_ndarray(format="rgb24") for frame in video.decode(stream)]


def score_clip(reference, generated):
    if len(reference) != 17 or len(generated) != 17:
        raise ValueError(
            f"Expected 17 paired frames, got {len(reference)} targets and {len(generated)} outputs"
        )
    psnr, ssim = [], []
    for ref, output in zip(reference, generated):
        psnr.append(peak_signal_noise_ratio(ref, output, data_range=255))
        ssim.append(
            structural_similarity(
                ref,
                output,
                data_range=255,
                channel_axis=-1,
                gaussian_weights=True,
                sigma=1.5,
                win_size=11,
                use_sample_covariance=True,
            )
        )
    return {"psnr_db": float(np.mean(psnr)), "ssim": float(np.mean(ssim))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--x264-avx2", type=int, nargs="+", default=())
    args = parser.parse_args()
    model_dir = Path(__file__).resolve().parents[2] / "tianyi/models" / args.model
    config = json.loads((model_dir / "config.json").read_text())
    cases = prepare_cases(config, args.output_dir, x264_avx2=args.x264_avx2)
    restore(config, cases)
    metric_names = ["psnr_db", "ssim"]
    perceptual = None
    if config.get("lpips") == "alex":
        from evaluation.davis_video_restoration.lpips_alex import AlexDistance

        perceptual = AlexDistance()
        metric_names.append("lpips_alex")
    rows = []
    for case in cases:
        target, output = read_frames(case["target"]), read_frames(case["output"])
        scores = score_clip(target, output)
        if perceptual is not None:
            scores["lpips_alex"] = perceptual(target, output)
        rows.append(
            {
                "position": case["position"],
                "sequence": case["sequence"],
                "seed": case["seed"],
                **scores,
            }
        )
    means = {key: float(np.mean([row[key] for row in rows])) for key in metric_names}
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"clips": rows, "macro_mean": means}, indent=2) + "\n"
    )
    print(json.dumps(means))


if __name__ == "__main__":
    main()
