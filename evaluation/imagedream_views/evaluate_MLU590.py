"""Evaluate ImageDream's four views on the two fixed reference images."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def score_views(sources, output, device):
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    clip_path = snapshot_download(
        "openai/clip-vit-large-patch14",
        revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
    )
    scorer = (
        CLIPModel.from_pretrained(
            clip_path, torch_dtype=torch.float32, local_files_only=True
        )
        .eval()
        .to(device)
    )
    processor = CLIPProcessor.from_pretrained(clip_path, local_files_only=True)
    results = []
    with torch.inference_mode():
        for position, (name, source) in enumerate(sources):
            views_dir = output / "views" / f"{position:02d}"
            paths = [views_dir / f"{index:02d}.png" for index in range(4)]
            images = []
            for path in (source, *paths):
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            batch = processor(images=images, return_tensors="pt").to(device)
            features = scorer.get_image_features(**batch)
            features = torch.nn.functional.normalize(features.float(), dim=-1)
            scores = (features[1:] @ features[0]).cpu().tolist()
            results.append(
                {"name": name, "view_scores": scores, "mean": sum(scores) / len(scores)}
            )

    return {
        "metric": "CLIP ViT-L/14 input-vs-view image cosine",
        "value": sum(row["mean"] for row in results) / len(results),
        "per_sample": results,
    }


def evaluate():
    from huggingface_hub import hf_hub_download

    from tianyi.platforms.MLU_590.imagedream.infer import (
        DEVICE,
        generate,
        load_pipeline,
        save_views,
    )

    cases = (
        ("armor", "Dragon armor, 3D asset"),
        (
            "Daenerys",
            "Daenerys Targaryen from game of throne, full body, blender 3d, "
            "artstation and behance, Disney Pixar, Mobile game character, clash royale, cute",
        ),
    )
    sources = {
        name: hf_hub_download(
            repo_id="Peng-Wang/ImageDream",
            repo_type="dataset",
            revision="2768890ce2e055504ca68bb84c4a400ce40c9f76",
            filename=f"Tab1Results/diffuse/sd-xl/{name}.png",
        )
        for name, _ in cases
    }
    output = Path("/outputs")
    pipeline = load_pipeline()
    for position, (name, prompt) in enumerate(cases):
        views = generate(pipeline, sources[name], prompt, 42 + position)
        save_views(views, output / "views" / f"{position:02d}")
    del pipeline

    result = score_views(sources.items(), output, DEVICE)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["value"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("imagedream",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "views-mlu590"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--imagedream",
            "-c",
            "from evaluation.imagedream_views.evaluate_MLU590 import evaluate; evaluate()",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )


if __name__ == "__main__":
    main()
