"""Prepare the 15 HyperMotion X-Dance pairs and score subject consistency."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image


def prepare(output):
    fixture = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    samples = fixture.pop("samples")
    reference_dir = output / "references"
    reference_dir.mkdir(parents=True, exist_ok=True)
    requests = []
    for position, sample in enumerate(samples):
        image = Path(hf_hub_download(**fixture, filename=sample["image"]))
        control = Path(hf_hub_download(**fixture, filename=sample["control"]))
        prompt_file = Path(hf_hub_download(**fixture, filename=sample["prompt"]))
        for path, key in ((image, "image_sha256"), (control, "control_sha256")):
            with path.open("rb") as stream:
                digest = hashlib.sha256(stream.read()).hexdigest()
            if digest != sample[key]:
                raise ValueError(
                    f"Unexpected X-Dance asset for sample {position}: {path.name}"
                )
        reference = reference_dir / f"{position:02d}.png"
        with Image.open(image) as source:
            source.convert("RGB").save(reference)
        requests.append(
            {
                "image": str(reference),
                "control": str(control),
                "prompt": prompt_file.read_text().strip(),
                "seed": 42 + position,
                "output": str(output / "videos" / f"{position:02d}.mp4"),
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.output_dir)
    else:
        from evaluation.xdance_video_control._score import score

        score(args.output_dir, expected_frames=32)


if __name__ == "__main__":
    main()
