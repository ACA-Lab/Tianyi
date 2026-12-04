"""Prepare the public ingredient sheet or score the generated video."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

FIXTURE = Path(__file__).with_name("fixture.json")
CLIP_REPO = "openai/clip-vit-large-patch14"
CLIP_REVISION = "e9dc81c5b40afe41c7c6034bd3cecac7b9d7cb0f"


def prepare(fixture, output):
    reference = output / "reference.jpg"
    with urlopen(fixture["reference"], timeout=60) as response:
        reference.write_bytes(response.read())
    with urlopen(fixture["workflow"], timeout=60) as response:
        workflow = json.load(response)
    node = next(
        node for node in workflow["nodes"] if node["id"] == fixture["prompt_node"]
    )
    request = {
        "image": str(reference),
        "prompt": node["widgets_values"][0],
        "seed": fixture["seed"],
        "output": str(output / "generated.mp4"),
    }
    (output / "requests.jsonl").write_text(json.dumps(request) + "\n")


def read_frames(path, indices):
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        for index in range(indices[-1] + 1):
            decoded, bgr = capture.read()
            if not decoded:
                raise ValueError(f"Could not decode frame {index} of {path}")
            if index in indices:
                frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if capture.read()[0]:
            raise ValueError(f"Expected {indices[-1] + 1} frames in {path}")
    finally:
        capture.release()
    return frames


def clip_cosines(frames, prompts):
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(4)
    processor = CLIPProcessor.from_pretrained(CLIP_REPO, revision=CLIP_REVISION)
    model = CLIPModel.from_pretrained(
        CLIP_REPO, revision=CLIP_REVISION, use_safetensors=True
    ).eval()
    with torch.inference_mode():
        text_batch = processor(
            text=prompts, padding=True, truncation=True, return_tensors="pt"
        )
        text = F.normalize(model.get_text_features(**text_batch).float(), dim=-1)
        cosines = []
        for frame in frames:
            inputs = processor(images=frame, return_tensors="pt")
            image = F.normalize(model.get_image_features(**inputs).float(), dim=-1)
            cosines.append((image @ text.T).squeeze(0).tolist())
    return cosines


def attribute_margins(cosines, attributes):
    best = [max(column) for column in zip(*cosines, strict=True)]
    return {
        attribute["name"]: positive - negative
        for attribute, positive, negative in zip(
            attributes, best[::2], best[1::2], strict=True
        )
    }


def score(fixture, output):
    attributes = fixture["attributes"]
    prompts = [
        attribute[key] for attribute in attributes for key in ("positive", "negative")
    ]
    cosines = clip_cosines(
        read_frames(output / "generated.mp4", fixture["frames"]), prompts
    )
    margins = attribute_margins(cosines, attributes)
    report = {
        "author_ingredients_clip_best_frame_margin_macro": sum(margins.values())
        / len(margins),
        "attribute_margins": margins,
        "sampled_frames": fixture["frames"],
        "frame_cosines": cosines,
    }
    result = json.dumps(report, indent=2)
    (output / "metrics.json").write_text(result + "\n")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score"))
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text())
    action = prepare if args.mode == "prepare" else score
    action(fixture, args.output_dir)


if __name__ == "__main__":
    main()
