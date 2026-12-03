"""Compare Live2Diff's processed-input and watercolor output GIFs using tolerant edge F1."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageSequence

URL = "https://raw.githubusercontent.com/TheDenk/cogvideox-controlnet/e21a4a3407eee8f372373fa1593297d7526caeeb/resources/car.mp4"
SHA256 = "6e738926f262a28b3b9af6573987905457ea82cdcadb0ec04ad9ab134324f5cc"
PROMPT = "watercolor illustration of a car driving along a mountain road"


def masks(image):
    edges = np.asarray(image.convert("L").filter(ImageFilter.FIND_EDGES)) > 64
    dilated = Image.fromarray(edges.astype(np.uint8) * 255).filter(
        ImageFilter.MaxFilter(3)
    )
    return edges, np.asarray(dilated) > 0


def score_gifs(input_path, output_path):
    scores = []
    with Image.open(input_path) as source, Image.open(output_path) as output:
        if (source.n_frames, output.n_frames) != (47, 44):
            raise ValueError(
                f"Expected 47 processed inputs and 44 outputs, got {source.n_frames} and {output.n_frames}"
            )
        for index, frame in enumerate(ImageSequence.Iterator(output)):
            source.seek(index)
            x, near_x = masks(source.convert("RGB"))
            y, near_y = masks(frame.convert("RGB"))
            precision = float(np.sum(y & near_x) / y.sum())
            recall = float(np.sum(x & near_y) / x.sum())
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            scores.append(
                {
                    "output_frame": index,
                    "raw_source_frame": index + 2,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cache = Path(torch.hub.get_dir()) / "datasets/live2diff"
    cache.mkdir(parents=True, exist_ok=True)
    video = cache / "car.mp4"
    if not video.is_file():
        torch.hub.download_url_to_file(URL, str(video), hash_prefix=SHA256)
    output = args.output_dir / "watercolor.gif"
    infer = import_module(f"tianyi.models.{args.model}.infer")
    infer.translate(video, PROMPT, output, 42)
    scores = score_gifs(output.with_name("watercolor_inp.gif"), output)
    with (args.output_dir / "frames.jsonl").open("w") as stream:
        for row in scores:
            stream.write(json.dumps(row) + "\n")
    result = {
        "frames": len(scores),
        **{
            f"mean_edge_{key}": sum(row[key] for row in scores) / len(scores)
            for key in ("precision", "recall", "f1")
        },
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
