"""Score VidXTend on the observed next eight frames of 15 MSR-VTT clips."""

import argparse
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
from torch.hub import download_url_to_file
from vidxtend.utils import fit_image

FIXTURE = Path(__file__).with_name("samples.json")


def prepare_frames(sample, output, *, x264_avx2=False):
    names = [output / f"{i:03d}.png" for i in range(1, 17)]
    if all(path.is_file() for path in names):
        return names

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as work:
        work = Path(work)
        source, clip = work / "source.mp4", work / "clip.mp4"
        download_url_to_file(
            sample["url"], str(source), hash_prefix=sample["source_sha256"]
        )
        duration = sample["end_seconds"] - sample["start_seconds"]
        ffmpeg = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
        encoder_options = []
        if x264_avx2:
            ffmpeg.extend(["-cpuflags", "-avx512"])
            encoder_options = ["-x264-params", "asm=avx2"]
        subprocess.run(
            [
                *ffmpeg,
                "-ss",
                str(sample["start_seconds"]),
                "-i",
                source,
                "-t",
                str(duration),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                *encoder_options,
                "-pix_fmt",
                "yuv420p",
                clip,
            ],
            check=True,
        )
        subprocess.run(
            [*ffmpeg, "-i", clip, "-vf", "fps=8", "-frames:v", "16", work / "%03d.png"],
            check=True,
        )
        if not all((work / path.name).is_file() for path in names):
            raise ValueError(f"{sample['video_id']} did not decode to sixteen frames")
        for path in names:
            (work / path.name).replace(path)
    return names


def psnr(mse):
    return 10 * math.log10(65025 / mse) if mse else math.inf


def score_clip(inputs, output):
    images = []
    for path in inputs:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    images = fit_image(images, width=256, height=256, fit="cover", anchor="top-left")
    last = np.asarray(images[7], dtype=np.float64)
    model_errors, baseline_errors, similarities = [], [], []
    for i, target in enumerate(images[8:]):
        with Image.open(output / f"{i:03d}.png") as frame:
            actual = np.asarray(frame.convert("RGB"))
        target = np.asarray(target)
        model_errors.append(np.mean((actual.astype(np.float64) - target) ** 2))
        baseline_errors.append(np.mean((last - target) ** 2))
        similarities.append(
            structural_similarity(actual, target, channel_axis=2, data_range=255)
        )
    return {
        "psnr_db": psnr(float(np.mean(model_errors))),
        "ssim": float(np.mean(similarities)),
        "last_frame_baseline_psnr_db": psnr(float(np.mean(baseline_errors))),
    }


def main(*, device="cuda", loader=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vidxtend"))
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--x264-avx2", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        from tianyi.models.vidxtend.infer import extend, load_pipeline, save_frames

        pipeline, settings = (loader or load_pipeline)(device=device)

    records = []
    for position, sample in enumerate(json.loads(FIXTURE.read_text())):
        video = sample["video_id"]
        seed = 42 + position
        frames = prepare_frames(
            sample,
            args.output_dir / "input" / video,
            x264_avx2=args.x264_avx2 and sample.get("x264_avx2", False),
        )
        output = args.output_dir / "generated" / video
        if not args.score_only:
            save_frames(
                extend(
                    pipeline,
                    settings,
                    frames[:8],
                    sample["caption"],
                    seed,
                    device=device,
                ),
                output,
            )
        records.append({"video_id": video, "seed": seed, **score_clip(frames, output)})

    metrics = ("psnr_db", "ssim", "last_frame_baseline_psnr_db")
    result = {key: sum(row[key] for row in records) / len(records) for key in metrics}
    result["samples"] = records
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["psnr_db"])


if __name__ == "__main__":
    main()
