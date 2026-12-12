"""Prepare the frozen VACE clip requests and score optical-flow direction agreement."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from tianyi.models.onlyflow.flow import FRAMES, extract_flow, load_raft, read_source

DATASET = "ali-vilab/VACE-Benchmark"
REVISION = "c70300e817d21c9fdb6bccddecadf8d57e02a0f3"
OUTPUT = Path("/outputs")
REQUESTS = OUTPUT / "requests.jsonl"


def prepare():
    source = {"repo_id": DATASET, "revision": REVISION, "repo_type": "dataset"}
    indices = Path(hf_hub_download(**source, filename="indices/real.txt"))
    rows = {
        row["sample_id"]: row
        for row in map(json.loads, indices.read_text().splitlines())
    }
    samples = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    requests = []
    for position, sample in enumerate(samples):
        row = rows[sample["id"]]
        video = Path(hf_hub_download(**source, filename=row["src_video"]))
        if sha256(video.read_bytes()).hexdigest() != sample["sha256"]:
            raise ValueError(f"Unexpected source video for {sample['id']}")
        directory = OUTPUT / sample["id"]
        requests.append(
            {
                "video": str(video),
                "prompt": row["en_prompt"],
                "seed": 42 + position,
                "output": str(directory / "generated.mp4"),
                "frame_dir": str(directory / "frames"),
            }
        )
    REQUESTS.write_text("".join(json.dumps(row) + "\n" for row in requests))


def direction_scores(condition, prediction):
    positions = torch.linspace(0, FRAMES - 1, FRAMES - 1)
    lower = positions.floor().long()
    upper = positions.ceil().long()
    alpha = (positions - lower).view(1, 1, FRAMES - 1, 1, 1)
    condition = condition[:, :, lower] * (1 - alpha) + condition[:, :, upper] * alpha
    condition_norm = torch.linalg.vector_norm(condition, dim=1)
    prediction_norm = torch.linalg.vector_norm(prediction, dim=1)
    mask = (condition_norm > 1.0) & (prediction_norm > 1.0)
    cosine = (condition * prediction).sum(dim=1) / (
        condition_norm * prediction_norm + 1e-8
    )
    return [
        float(values[valid].mean()) if valid.any() else None
        for values, valid in zip(cosine[0], mask[0], strict=True)
    ]


def load_frames(directory):
    frames = []
    for index in range(FRAMES):
        with Image.open(directory / f"{index:04d}.png") as frame:
            frames.append(pil_to_tensor(frame))
    return torch.stack(frames)


def average(values):
    finite = [value for value in values if value is not None]
    return sum(finite) / len(finite) if finite else None


def score(device="cuda"):
    torch.set_num_threads(8)
    torch.backends.cuda.enable_cudnn_sdp(False)
    raft = load_raft().to(device)
    results = []
    for line in REQUESTS.read_text().splitlines():
        row = json.loads(line)
        _, source = read_source(row["video"])
        conditioning = extract_flow(raft, source)
        prediction = extract_flow(raft, load_frames(Path(row["frame_dir"])))
        pairs = direction_scores(conditioning, prediction)
        results.append(
            {
                "video": row["output"],
                "direction_cosine_mean": average(pairs),
                "direction_cosine_per_pair": pairs,
            }
        )
    report = {
        "vace_v2v_gray10_raft_flow_direction_cosine_macro": average(
            row["direction_cosine_mean"] for row in results
        ),
        "samples": results,
    }
    summary = json.dumps(report, indent=2)
    (OUTPUT / "scores.json").write_text(summary + "\n")
    print(summary)


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    if parser.parse_args().stage == "prepare":
        prepare()
    else:
        score(device)


if __name__ == "__main__":
    main()
