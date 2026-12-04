"""Recreate the scored PMRF inputs from the frozen Wikimedia portrait crops."""

import hashlib
import json
import random
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torchvision.transforms.functional import to_pil_image, to_tensor
from utils.create_degradation import create_degradation

from evaluation.commons_portraits.data import references
from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt

PROMPT = (
    "Restore the degraded face portrait to a natural-looking image while preserving "
    "the person’s identity and facial features."
)


def prepare(count, output):
    samples = json.loads(Path(__file__).with_name("samples.json").read_text())[:count]
    portraits = dict(references(positions={sample["position"] for sample in samples}))
    degrade = create_degradation("difface")
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)

    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    with tarfile.open(archive) as data:
        original = json.load(data.extractfile(f"{MEMBERS}/judge_prompt.json"))["adjust"]
    schema = json.loads((ROOT / "response_schema.json").read_text())
    (output / "rubrics.json").write_text(
        json.dumps({"adjust": judge_prompt(original, schema)})
    )

    with (output / "requests.jsonl").open("w") as requests:
        for index, sample in enumerate(samples):
            seed = sample["degradation_seed"]
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            degraded, _ = degrade(to_tensor(portraits[sample["position"]]))
            image = to_pil_image(degraded.mul(255).round().byte())
            sample_id = f"m1448-face-{index:03d}"
            if hashlib.sha256(image.tobytes()).hexdigest() != sample["rgb_sha256"]:
                raise ValueError(
                    f"Degraded portrait differs from the archived input for {sample_id}"
                )
            path = inputs / f"{sample_id}.png"
            image.save(path)
            request = {
                "sample_id": sample_id,
                "image": str(path),
                "edit_type": "adjust",
                "prompt": PROMPT,
                "seed": 42 + index,
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            requests.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
