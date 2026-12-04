"""Prepare and score the frozen 15 Kubric motion-preservation clips."""

import argparse
import csv
import json
import math
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

FIXTURE = json.loads(Path(__file__).with_name("fixtures.json").read_text())
FRAME_COUNT = FIXTURE["frames"]
SIZE = tuple(FIXTURE["size"])
FLOW_ARGS = (0.5, 3, 15, 3, 5, 1.2, 0)


def prepare(output):
    inputs = output / "input"
    inputs.mkdir(parents=True, exist_ok=True)
    with (output / "requests.jsonl").open("w") as requests:
        for sample in FIXTURE["samples"]:
            clip = Path(
                hf_hub_download(**FIXTURE["dataset"], filename=sample["source"])
            )
            data = clip.read_bytes()
            if sha256(data).hexdigest() != sample["sha256"]:
                raise ValueError(f"Unexpected bytes for {sample['source']}")
            name = f"{sample['id']}.mp4"
            (inputs / name).write_bytes(data)
            requests.write(
                json.dumps(
                    {
                        "video": str(inputs / name),
                        "output": str(output / "generated" / name),
                        "prompt": FIXTURE["prompt"],
                        "seed": sample["seed"],
                    }
                )
                + "\n"
            )


def luma_frames(path, limit):
    clip = cv2.VideoCapture(str(path))
    frames = []
    try:
        while len(frames) < limit:
            decoded, frame = clip.read()
            if not decoded:
                break
            if frame.shape[:2] != SIZE[::-1]:
                raise ValueError(f"Unexpected resolution for {path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        clip.release()
    return frames


def ssim(first, second):
    def blur(image):
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    mu_first, mu_second = blur(first), blur(second)
    var_first = blur(first**2) - mu_first**2
    var_second = blur(second**2) - mu_second**2
    covariance = blur(first * second) - mu_first * mu_second
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return np.mean(
        (2 * mu_first * mu_second + c1)
        * (2 * covariance + c2)
        / ((mu_first**2 + mu_second**2 + c1) * (var_first + var_second + c2))
    )


def score_clip(source, output):
    original = luma_frames(source, FRAME_COUNT)
    generated = luma_frames(output, FRAME_COUNT + 1)
    if len(original) != FRAME_COUNT or len(generated) != FRAME_COUNT:
        raise ValueError(f"Unexpected frame count for {source} or {output}")
    psnr, similarities, endpoint_errors = [], [], []
    eligible = predicted = matched = 0
    source_magnitude = output_magnitude = 0.0
    for first, second in zip(original, generated, strict=True):
        a, b = first.astype(np.float64), second.astype(np.float64)
        mse = float(np.mean((a - b) ** 2))
        psnr.append(10 * math.log10(255**2 / mse) if mse else math.inf)
        similarities.append(ssim(a, b))
    for index in range(FRAME_COUNT - 1):
        first = cv2.calcOpticalFlowFarneback(
            original[index], original[index + 1], None, *FLOW_ARGS
        )
        second = cv2.calcOpticalFlowFarneback(
            generated[index], generated[index + 1], None, *FLOW_ARGS
        )
        magnitude = np.linalg.norm(first, axis=2)
        magnitude_out = np.linalg.norm(second, axis=2)
        mask = magnitude >= 0.5
        valid = magnitude_out >= 0.5
        cosine = np.sum(first * second, axis=2) / np.maximum(
            magnitude * magnitude_out, 1e-8
        )
        eligible += int(mask.sum())
        predicted += int((valid & mask).sum())
        source_magnitude += float(magnitude[mask].sum(dtype=np.float64))
        output_magnitude += float(magnitude_out[mask].sum(dtype=np.float64))
        matched += int(((cosine >= math.cos(math.pi / 4)) & valid & mask).sum())
        endpoint_errors.append(
            float(np.linalg.norm(first - second, axis=2)[mask].sum(dtype=np.float64))
        )
    if not eligible:
        raise ValueError(f"No source motion pixels in {source}")
    return {
        "flow_direction_agreement_within_45deg": matched / eligible,
        "flow_prediction_valid_coverage": predicted / eligible,
        "flow_endpoint_error_px_per_frame": sum(endpoint_errors) / eligible,
        "mean_psnr_luma_db_vs_conditioning_source": float(np.mean(psnr)),
        "mean_ssim_luma_vs_conditioning_source": float(np.mean(similarities)),
        "source_motion_pixels_scored": eligible,
        "mean_source_flow_magnitude_px_per_frame": source_magnitude / eligible,
        "mean_output_flow_magnitude_on_source_motion_pixels_px_per_frame": output_magnitude
        / eligible,
    }


def score(output):
    rows = []
    for sample in FIXTURE["samples"]:
        name = f"{sample['id']}.mp4"
        metrics = score_clip(output / "input" / name, output / "generated" / name)
        rows.append({"fixture_id": sample["id"], "seed": sample["seed"], **metrics})
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    names = (
        "flow_direction_agreement_within_45deg",
        "flow_prediction_valid_coverage",
        "flow_endpoint_error_px_per_frame",
        "mean_psnr_luma_db_vs_conditioning_source",
        "mean_ssim_luma_vs_conditioning_source",
    )
    result = {}
    for name in names:
        values = [row[name] for row in rows]
        result[name] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
        }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage = prepare if args.stage == "prepare" else score
    stage(args.output)


if __name__ == "__main__":
    main()
