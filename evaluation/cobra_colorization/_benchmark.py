"""Prepare Cobra's 50 comic line drawings and their contextual references."""

import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

import cobra_native
import torch
from cobra_utils.utils import res_skip
from huggingface_hub import hf_hub_download
from PIL import Image

HERE = Path(__file__).resolve().parent
SOURCE = "https://www.peppercarrot.com/0_sources/"
INSTRUCTION = "Colorize the line art using the three other pages as contextual color references while preserving the original drawing."


def download_pages(directory, files):
    for name, expected in files.items():
        path = directory / Path(name).name
        if not path.exists():
            with urlopen(SOURCE + name, timeout=60) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Source comic page differs from the archived input: {name}"
            )


def prepare(count, output):
    manifest = json.loads((HERE / "pages.json").read_text())
    pages = output / "pages"
    lines = output / "lines"
    pages.mkdir(parents=True, exist_ok=True)
    lines.mkdir(exist_ok=True)
    checkpoint = hf_hub_download(
        "JunhaoZhuang/Cobra",
        "LE/erika.pth",
        revision="ee2fd07574c9ea8582a7045620b9901998b42bce",
    )
    torch.set_num_threads(8)
    extractor = res_skip().eval()
    extractor.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    cobra_native.line_model = extractor

    selected = manifest["samples"][:count]
    needed = {name: manifest["files"][name] for sample in selected for name in sample}
    download_pages(pages, needed)
    with (output / "requests.jsonl").open("w") as stream:
        for position, (query, *reference_names) in enumerate(selected):
            sample_id = f"imgedit-m973-colorize-{position + 1:03d}"
            with Image.open(pages / Path(query).name) as source:
                rgb = source.convert("RGB")
            line, _ = cobra_native.extract_line_image(rgb, cobra_native.get_rate(rgb))
            line_path = lines / f"{sample_id}.png"
            line.save(line_path)
            references = [str(pages / Path(name).name) for name in reference_names]
            row = {
                "sample_id": sample_id,
                "prompt": INSTRUCTION,
                "edit_type": "colorization",
                "seed": 42 + position,
                "image": [str(line_path), *references],
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            stream.write(json.dumps(row) + "\n")
    (output / "rubrics.json").write_bytes((HERE / "rubrics.json").read_bytes())


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
