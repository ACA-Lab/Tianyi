"""Run SAMA-14B on 20 ReCo-Bench clips and measure frame-text alignment."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from evaluation.sama_reco_bench.evaluate import FIXTURES, ROOT
from evaluation.sama_reco_bench.score import FRAME_INDICES, extract_frames


def score():
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    name = "openai/clip-vit-large-patch14"
    revision = "e9dc81c5b40afe41c7c6034bd3cecac7b9d7cb0f"
    processor = CLIPProcessor.from_pretrained(name, revision=revision, use_fast=False)
    model = CLIPModel.from_pretrained(
        name, revision=revision, use_safetensors=True
    ).eval()
    output = Path("/outputs")
    scores = []
    with torch.inference_mode(), TemporaryDirectory() as directory:
        for row in json.loads(FIXTURES.read_text()):
            position = row["case_position"]
            video = output / "videos" / f"{position:03d}.mp4"
            frames = []
            for path in extract_frames(video, Path(directory)):
                with Image.open(path) as image:
                    frames.append(image.convert("RGB"))
            text = processor(
                text=[row["prompt"]],
                padding=True,
                truncation=True,
                max_length=model.config.text_config.max_position_embeddings,
                return_tensors="pt",
            )
            images = processor(images=frames, return_tensors="pt")
            text_features = F.normalize(model.get_text_features(**text), dim=-1)
            image_features = F.normalize(model.get_image_features(**images), dim=-1)
            values = (image_features @ text_features.T).flatten().tolist()
            scores.append(
                dict(
                    case_position=position,
                    task=row["task"],
                    cosine_by_frame=dict(zip(FRAME_INDICES, values)),
                    mean_frame_text_cosine=mean(values),
                )
            )

    metrics = {
        "overall_mean_video_score": mean(s["mean_frame_text_cosine"] for s in scores),
        "per_task_mean_video_score": {
            task: mean(s["mean_frame_text_cosine"] for s in scores if s["task"] == task)
            for task in ("add", "remove", "replace", "style")
        },
        "per_case": scores,
    }
    (output / "clip_alignment.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["overall_mean_video_score"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/sama_reco_bench"
    )
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--score", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.score:
        score()
        return

    output = args.output_dir.resolve()
    env = dict(
        os.environ, TIANYI_OUTPUT_DIR=str(output), TIANYI_MUXI_OMP_NUM_THREADS="6"
    )
    launcher = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    if not args.score_only:
        subprocess.run(
            [
                *launcher,
                "evaluation.sama_reco_bench.evaluate",
                "--prepare-only",
                "--output-dir",
                "/outputs",
            ],
            env=env,
            check=True,
        )
        runner = ROOT / "tianyi/platforms/MUXI_C500/sama_14b/run.sh"
        subprocess.run(
            [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )

    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/transformers-4.50"
    subprocess.run(
        [*launcher, "evaluation.sama_reco_bench.evaluate_MUXIC500", "--score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
