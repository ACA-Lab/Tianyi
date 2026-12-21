"""Score the native 48 frames per prompt using OpenAI CLIP ViT-L/14."""

import json
import math
from pathlib import Path

import clip
import cv2
import torch
from PIL import Image

OUTPUT = Path("/outputs")


@torch.inference_mode()
def score(requests):
    cache = Path(torch.hub.get_dir()) / "checkpoints/clip"
    model, preprocess = clip.load("ViT-L/14", device="cuda", download_root=str(cache))
    model.eval()
    results = []
    for request in requests:
        video = Path(request["output"]) / "turntable.mp4"
        text = model.encode_text(
            clip.tokenize([request["prompt"]], truncate=True).to("cuda")
        )
        text = text / text.norm(dim=-1, keepdim=True)
        reader = cv2.VideoCapture(str(video))
        values = []
        try:
            while True:
                ok, frame = reader.read()
                if not ok:
                    break
                if frame.shape[:2] != (128, 128):
                    raise ValueError(f"Expected 128×128 frames in {video}")
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                features = model.encode_image(preprocess(image).unsqueeze(0).to("cuda"))
                features = features / features.norm(dim=-1, keepdim=True)
                values.append(((features * text).sum(dim=-1) * 100).item())
        finally:
            reader.release()
        if len(values) != 48 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Expected 48 valid view scores for {video}")
        results.append(
            {**request, "view_scores": values, "clip_score": math.fsum(values) / 48}
        )
    return {
        "metric": "CLIP score",
        "value": math.fsum(row["clip_score"] for row in results) / 25,
        "results": results,
    }


if __name__ == "__main__":
    rows = [
        json.loads(line)
        for line in (OUTPUT / "requests.jsonl").read_text().splitlines()
    ]
    if len(rows) != 25:
        raise ValueError("Expected all 25 frozen GPT-Eval3D prompts")
    (OUTPUT / "metrics.json").write_text(json.dumps(score(rows), indent=2) + "\n")
