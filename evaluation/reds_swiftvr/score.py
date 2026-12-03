"""Score the 97 emitted RGB frames per REDS sequence and macro-average the results."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from evaluation.reds_swiftvr.prepare import OUTPUT_FRAMES, REFERENCE, SEQUENCES


def load_rgb(path):
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as image:
        pixels = np.asarray(image.convert("RGB"))
    return pixels, hashlib.sha256(data).hexdigest()


def score_frame(reference_path, prediction_path):
    reference, reference_sha256 = load_rgb(reference_path)
    prediction, prediction_sha256 = load_rgb(prediction_path)
    if reference.shape != (720, 1280, 3) or prediction.shape != (704, 1280, 3):
        raise ValueError(
            f"Unexpected REDS frame size for {reference_path} and {prediction_path}"
        )
    target = reference[:704]
    return {
        "frame": reference_path.name,
        "psnr_db": float(peak_signal_noise_ratio(target, prediction, data_range=255)),
        "ssim": float(
            structural_similarity(target, prediction, data_range=255, channel_axis=2)
        ),
        "prediction_sha256": prediction_sha256,
        "reference_sha256": reference_sha256,
    }


def score_sequence(output, sequence):
    frames = [f"{i:08d}.png" for i in range(OUTPUT_FRAMES)]
    prediction = output / "restored" / sequence
    if sorted(path.name for path in prediction.glob("*.png")) != frames:
        raise ValueError(
            f"{sequence} must contain the first {OUTPUT_FRAMES} output frames"
        )
    reference = output / "dataset" / REFERENCE / sequence
    return {
        "sequence": sequence,
        "frames": [
            score_frame(reference / frame, prediction / frame) for frame in frames
        ],
    }


def summarize(sequences):
    per_sequence = [
        {
            "sequence": row["sequence"],
            "frames_scored": len(row["frames"]),
            "mean_psnr_db": float(
                np.mean([frame["psnr_db"] for frame in row["frames"]])
            ),
            "mean_ssim": float(np.mean([frame["ssim"] for frame in row["frames"]])),
        }
        for row in sequences
    ]
    return {
        "scored_sequences": len(per_sequence),
        "scored_frames": sum(row["frames_scored"] for row in per_sequence),
        "psnr_db_macro": float(np.mean([row["mean_psnr_db"] for row in per_sequence])),
        "ssim_macro": float(np.mean([row["mean_ssim"] for row in per_sequence])),
        "per_sequence": per_sequence,
    }


def score(output):
    with ProcessPoolExecutor(max_workers=8) as pool:
        sequences = list(pool.map(score_sequence, [output] * len(SEQUENCES), SEQUENCES))
    with (output / "frames.jsonl").open("w") as stream:
        for row in sequences:
            for frame in row["frames"]:
                stream.write(json.dumps({"sequence": row["sequence"], **frame}) + "\n")
    (output / "metrics.json").write_text(
        json.dumps(summarize(sequences), indent=2) + "\n"
    )


if __name__ == "__main__":
    score(Path("/outputs"))
