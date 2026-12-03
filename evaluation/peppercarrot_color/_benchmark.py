"""Restore the original comic pages and prepare the dedicated colorization rubric."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt

COMICS = {
    "repo_id": "sagnik-mukherjee/codex-opencomic-dev",
    "repo_type": "dataset",
    "revision": "fcf1207c1ff12543872de8cc2d146a4aadfc1f22",
}
REFERENCE = "images/pepper_carrot_ep03/page_0003.jpg"
INSTRUCTION = "Colorize the grayscale comic page using the colored character reference; preserve the panel layout, linework, characters, and scene."


def color_rubric(original, schema):
    rubric = judge_prompt(original, schema)
    rubric["text"] = rubric["text"].replace(
        "two images (before and after editing) and the corresponding editing instructions.",
        "named reference inputs in this order: 1. condition_image: Grayscale comic page to colorize; preserve page structure.; "
        "2. color_reference: Separate color page displaying the same named Pepper and/or Carrot characters.. "
        "The final image is the generated edited result. Assess colorization of the first grayscale comic page using the second image "
        "as the color reference for the shared named characters, preserving page and line structure.",
    )
    return rubric


def prepare(count, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    pages = json.loads(Path(__file__).with_name("pages.json").read_text())
    reference = inputs / "color-reference.jpg"
    data = Path(hf_hub_download(**COMICS, filename=REFERENCE)).read_bytes()
    reference.write_bytes(data)
    reference_sha = hashlib.sha256(data).hexdigest()
    with (output / "requests.jsonl").open("w") as requests:
        for index, page in enumerate(pages[:count], 1):
            sid = f"m2064-comic-{index:03d}"
            path = inputs / f"{sid}.png"
            with Image.open(hf_hub_download(**COMICS, filename=page)) as color:
                color.convert("L").convert("RGB").save(path)
            req = {
                "sample_id": sid,
                "edit_type": "replace",
                "prompt": INSTRUCTION,
                "seed": index + 41,
                "image": [str(path), str(reference)],
                "source_sha256": {
                    "condition_image": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "color_reference": reference_sha,
                },
                "output": str(output / "images" / (sid + ".png")),
            }
            requests.write(json.dumps(req) + "\n")
    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    with tarfile.open(archive) as benchmark:
        original = json.load(benchmark.extractfile(f"{MEMBERS}/judge_prompt.json"))[
            "replace"
        ]
    schema = json.loads((ROOT / "response_schema.json").read_text())
    (output / "rubrics.json").write_text(
        json.dumps({"replace": color_rubric(original, schema)})
    )


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
