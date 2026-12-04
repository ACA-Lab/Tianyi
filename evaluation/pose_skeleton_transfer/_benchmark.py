"""Extract the frozen DWPose maps and pair each with its Syn-Vis portrait."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import torch
from custom_controlnet_aux.dwpose import DwposeDetector, Wholebody
from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.pose_photo_transfer._benchmark import pairs

ROOT = Path(__file__).parent
INSTRUCTION = "apply pose from image 1 with reference from image 2"
YOLO = {
    "repo_id": "fashn-ai/DWPose",
    "revision": "548b5df25b84d9f4aac0611dfa1c2a7a12f15571",
    "filename": "yolox_l.onnx",
}
POSE = {
    "repo_id": "hr16/DWPose-TorchScript-BatchSize5",
    "revision": "359d662a9b33b73f6d0f21732baf8845f17bb4be",
    "filename": "dw-ll_ucoco_384_bs5.torchscript.pt",
}


def load_detector():
    torch.set_num_threads(4)
    return DwposeDetector(
        Wholebody(
            hf_hub_download(**YOLO), hf_hub_download(**POSE), torchscript_device="cpu"
        )
    )


def verify(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected bytes for {path}")


def prepare(count, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    rubric = {
        "text": (ROOT / "rubric.txt").read_text(),
        "labels": [
            "Prompt Compliance",
            "Visual Naturalness",
            "Physical & Detail Integrity",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"pose_transfer": rubric}))
    fixture = json.loads((ROOT / "fixtures.json").read_text())
    detector = load_detector()
    with (output / "requests.jsonl").open("w") as out:
        for index, face, reference in pairs(count, inputs):
            row = fixture[index - 1]
            sid = f"m2069-pose-{index:03d}"
            verify(face, row["identity_sha256"])
            verify(reference, row["source_sha256"])
            pose = inputs / f"{sid}.png"
            if not pose.is_file():
                with Image.open(reference) as source:
                    detector(
                        source.convert("RGB"),
                        detect_resolution=512,
                        include_body=True,
                        include_hand=True,
                        include_face=True,
                    ).save(pose)
            verify(pose, row["pose_map_sha256"])
            out.write(
                json.dumps(
                    {
                        "sample_id": sid,
                        "seed": index + 41,
                        "edit_type": "pose_transfer",
                        "image": [str(pose), str(face)],
                        "prompt": INSTRUCTION,
                        "source_sha256": {
                            "pose_skeleton": row["pose_map_sha256"],
                            "identity_reference": row["identity_sha256"],
                        },
                        "output": str(output / "images" / f"{sid}.png"),
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
