"""Prepare the Pepper&Carrot AnyLine inputs and role-aware ImgEdit rubric."""

import json
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt
from evaluation.peppercarrot_color._benchmark import COMICS, REFERENCE
from evaluation.peppercarrot_lineart._anyline import lineart, load_detectors

HERE = Path(__file__).parent
INSTRUCTION = "Use the colored character reference to render the character and scene following the lineart structure and contours."


def lineart_rubric(original, schema):
    rubric = judge_prompt(original, schema)
    rubric["text"] = rubric["text"].replace(
        "You will be given two images (before and after editing) and the corresponding editing instructions.",
        "You will be given named reference inputs in this order: "
        "1. condition_image: Author AnyLine manga_line structure map, extracted from the comic page.; "
        "2. color_reference: A separate color comic page depicting the same Pepper and/or Carrot characters.. "
        "The final image is the generated edited result. Assess the generated image against the first lineart structure "
        "and the second color reference for the shared characters, preserving composition and identity.",
    )
    return rubric


def verify(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected input bytes for {path}")


def prepare(count, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    fixture = json.loads((HERE / "fixtures.json").read_text())
    pages = json.loads((HERE.parent / "peppercarrot_color" / "pages.json").read_text())
    reference = inputs / "color-reference.jpg"
    reference.write_bytes(
        Path(hf_hub_download(**COMICS, filename=REFERENCE)).read_bytes()
    )
    verify(reference, fixture["reference_sha256"])
    detectors = load_detectors()
    with (output / "requests.jsonl").open("w") as requests:
        for index, (page, hashes) in enumerate(
            zip(pages[:count], fixture["pages"][:count])
        ):
            sid = f"m2068-lineart-{index + 1:03d}"
            path = inputs / f"{sid}.png"
            if not path.is_file():
                source = Path(hf_hub_download(**COMICS, filename=page))
                verify(source, hashes["source_sha256"])
                with Image.open(source) as image:
                    lineart(image, *detectors).save(path)
            verify(path, hashes["lineart_sha256"])
            requests.write(
                json.dumps(
                    {
                        "sample_id": sid,
                        "edit_type": "replace",
                        "prompt": INSTRUCTION,
                        "seed": 42 + index,
                        "image": [str(path), str(reference)],
                        "source_sha256": {
                            "condition_image": hashes["lineart_sha256"],
                            "color_reference": fixture["reference_sha256"],
                        },
                        "output": str(output / "images" / f"{sid}.png"),
                    }
                )
                + "\n"
            )
    with tarfile.open(hf_hub_download(**DATASET, filename="Benchmark.tar")) as archive:
        original = json.load(archive.extractfile(f"{MEMBERS}/judge_prompt.json"))[
            "replace"
        ]
    schema = json.loads((ROOT / "response_schema.json").read_text())
    (output / "rubrics.json").write_text(
        json.dumps({"replace": lineart_rubric(original, schema)})
    )


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
