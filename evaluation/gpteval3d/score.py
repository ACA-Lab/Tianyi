"""Score each native Shap-E view with OpenAI CLIP ViT-L/14."""

import json
import math
from pathlib import Path

import clip
import torch
from PIL import Image

OUTPUT = Path("/outputs")


@torch.inference_mode()
def score(rows, device="cuda"):
    cache = Path(torch.hub.get_dir()) / "checkpoints/clip"
    model, preprocess = clip.load("ViT-L/14", device=device, download_root=str(cache))
    results = []
    for row in rows:
        directory = Path(row["output"])
        tokens = clip.tokenize([row["prompt"]], truncate=True).to(device)
        text = model.encode_text(tokens)
        text = text / text.norm(dim=-1, keepdim=True)
        scores = []
        for index in range(20):
            path = directory / f"frame_{index:02d}.png"
            with Image.open(path) as image:
                if image.size != (64, 64):
                    raise ValueError(f"Expected a native 64-pixel view: {path}")
                tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
            features = model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
            similarity = ((features * text).sum(dim=-1) * 100).item()
            if not math.isfinite(similarity):
                raise ValueError(f"Non-finite CLIP score: {path}")
            scores.append(similarity)
        results.append(
            {**row, "view_scores": scores, "clip_score": math.fsum(scores) / 20}
        )
    return {
        "metric": "CLIP score",
        "value": sum(row["clip_score"] for row in results) / len(results),
        "results": results,
    }


def main(device="cuda"):
    rows = [
        json.loads(line)
        for line in (OUTPUT / "requests.jsonl").read_text().splitlines()
    ]
    (OUTPUT / "metrics.json").write_text(
        json.dumps(score(rows, device), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
