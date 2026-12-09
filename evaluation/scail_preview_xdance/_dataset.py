"""Prepare the fixed X-Dance reference and pose pairs for SCAIL Preview."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image


def prepare(output, fixtures=Path(__file__).with_name("fixtures.json")):
    source = json.loads(fixtures.read_text())
    samples = source.pop("samples")
    references = output / "references"
    references.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, sample in enumerate(samples):
        row = {}
        for kind in ("image", "control"):
            path = Path(hf_hub_download(**source, filename=sample[kind]))
            with path.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != sample[f"{kind}_sha256"]
                ):
                    raise ValueError(f"Unexpected X-Dance {kind} at position {index}")
            row[kind] = str(path)
        reference = references / f"{index:02d}.png"
        with Image.open(row["image"]) as image:
            image.convert("RGB").save(reference)
        row["image"] = str(reference)
        prompt = Path(hf_hub_download(**source, filename=sample["prompt"]))
        rows.append(
            {
                **row,
                "prompt": prompt.read_text().strip(),
                "seed": 42 + index,
                "output": str(output / "videos" / f"{index:02d}.mp4"),
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
