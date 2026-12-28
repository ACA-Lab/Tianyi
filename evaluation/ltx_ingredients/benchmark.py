"""Prepare the public ingredient sheet or score the generated video."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

FIXTURES = {"ingredients": "fixture.json", "multishot": "multishot.json"}
CLIP_REPO = "openai/clip-vit-large-patch14"
CLIP_REVISION = "e9dc81c5b40afe41c7c6034bd3cecac7b9d7cb0f"


def prepare(fixture, output):
    reference = output / "reference.jpg"
    with urlopen(fixture["reference"], timeout=60) as response:
        data = response.read()
    if checksum := fixture.get("reference_sha256"):
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("Ingredients reference sheet checksum changed")
    reference.write_bytes(data)
    if "workflow" in fixture:
        with urlopen(fixture["workflow"], timeout=60) as response:
            workflow = json.load(response)
        node = next(
            node for node in workflow["nodes"] if node["id"] == fixture["prompt_node"]
        )
        prompt = node["widgets_values"][0]
    else:
        prompt = fixture["prompt"]
    request = {
        "image": str(reference),
        "prompt": prompt,
        "seed": fixture["seed"],
        "output": str(output / "generated.mp4"),
    }
    (output / "requests.jsonl").write_text(json.dumps(request) + "\n")


def read_frames(path, indices, track_cut):
    import cv2
    import numpy as np
    from PIL import Image

    capture = cv2.VideoCapture(str(path))
    frames = []
    differences = []
    previous = None
    fps = capture.get(cv2.CAP_PROP_FPS)
    try:
        for index in range(indices[-1] + 1):
            decoded, bgr = capture.read()
            if not decoded:
                raise ValueError(f"Could not decode frame {index} of {path}")
            if track_cut:
                current = bgr.astype(np.int16)
                if previous is not None:
                    differences.append(float(np.abs(current - previous).mean()))
                previous = current
            if index in indices:
                frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if capture.read()[0]:
            raise ValueError(f"Expected {indices[-1] + 1} frames in {path}")
    finally:
        capture.release()
    return frames, differences, fps


def cut_timing(differences, requested_frame, fps):
    peak_frame = max(range(len(differences)), key=differences.__getitem__) + 1
    return {
        "requested_frame": requested_frame,
        "peak_frame": peak_frame,
        "error_frames": peak_frame - requested_frame,
        "error_seconds": (peak_frame - requested_frame) / fps,
        "adjacent_frame_rgb_differences": differences,
    }


def clip_cosines(frames, prompts):
    # The CPU PyTorch runtime cannot load the optional MLU extension.
    sys.modules.setdefault("torch_mlu", None)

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
    frames, differences, fps = read_frames(
        output / "generated.mp4", fixture["frames"], "cut_frame" in fixture
    )
    if "fps" in fixture and abs(fps - fixture["fps"]) > 0.01:
        raise ValueError(f"Expected {fixture['fps']} fps, got {fps}")
    if "size" in fixture and any(
        list(frame.size) != fixture["size"] for frame in frames
    ):
        raise ValueError(f"Expected video frame size {fixture['size']}")
    cosines = clip_cosines(frames, prompts)
    margins = attribute_margins(cosines, attributes)
    report = {
        fixture["metric"]: sum(margins.values()) / len(margins),
        "attribute_margins": margins,
        "sampled_frames": fixture["frames"],
        "frame_cosines": cosines,
    }
    if "cut_frame" in fixture:
        report["cut_timing"] = cut_timing(differences, fixture["cut_frame"], fps)
    result = json.dumps(report, indent=2)
    (output / "metrics.json").write_text(result + "\n")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score"))
    parser.add_argument("--variant", choices=FIXTURES, default="ingredients")
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    fixture = json.loads(Path(__file__).with_name(FIXTURES[args.variant]).read_text())
    action = prepare if args.mode == "prepare" else score
    action(fixture, args.output_dir)


if __name__ == "__main__":
    main()
