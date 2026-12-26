"""Prepare the frozen ToonOut action and pose inputs and score their anime lines."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

from controlnet_aux.lineart_anime import LineartAnimeDetector
from huggingface_hub import hf_hub_download

from evaluation.coco_control._benchmark import (
    OUTPUT,
    ConditionImage,
    score,
    write_requests,
)
from evaluation.coco_control.learned_lines import REPOSITORY, REVISION, LineMaps


def sources(output):
    manifest = json.loads(Path(__file__).with_name("samples.json").read_text())
    directory = output / "sources"
    directory.mkdir(parents=True, exist_ok=True)
    for archive in manifest["archives"]:
        path = hf_hub_download(
            "joelseytre/toonout",
            f"data/{archive}",
            revision=manifest["revision"],
            repo_type="dataset",
        )
        with tarfile.open(path) as tar:
            for item in manifest["samples"]:
                if item["archive"] == archive:
                    source = directory / f"{item['sample_index']:03d}.png"
                    data = tar.extractfile(item["image_id"]).read()
                    if hashlib.sha256(data).hexdigest() != item["source_sha256"]:
                        raise ValueError(
                            f"ToonOut source digest differs for {item['image_id']}"
                        )
                    source.write_bytes(data)
                    yield item, source


def run(mode, *, device="cuda:0", min_output_std=None):
    checkpoint = hf_hub_download(REPOSITORY, "netG.pth", revision=REVISION)
    detector = LineartAnimeDetector.from_pretrained(Path(checkpoint).parent).to(device)
    protocol = ConditionImage(LineMaps(detector))
    if mode == "prepare":
        write_requests(OUTPUT, protocol, sources(OUTPUT))
    else:
        score(OUTPUT, protocol, min_output_std=min_output_std)


if __name__ == "__main__":
    mode, _model = sys.argv[1:]
    run(mode)
