"""Fetch the ten NASA/JSC ISS075 photographs and build paired 4× inputs."""

import json
from pathlib import Path

import torch
from PIL import Image


def image_pair(path):
    with Image.open(path) as original:
        w, h = original.size
        side = min(w, h)
        x, y = (w - side) // 2, (h - side) // 2
        target = (
            original.convert("RGB")
            .crop((x, y, x + side, y + side))
            .resize((512, 512), Image.Resampling.LANCZOS)
        )
    return target, target.resize((128, 128), Image.Resampling.BICUBIC)


def source_photos():
    cache = Path(torch.hub.get_dir()) / "datasets/nasa-iss075"
    cache.mkdir(parents=True, exist_ok=True)
    photos = json.loads(Path(__file__).with_name("photos.json").read_text())
    for row in photos:
        source = cache / row["url"].rsplit("/", 1)[-1]
        if not source.is_file():
            torch.hub.download_url_to_file(
                row["url"], str(source), hash_prefix=row["sha256"]
            )
        yield source


def prepare(output):
    for group in ("reference", "input"):
        (output / group).mkdir(parents=True, exist_ok=True)
    with (output / "requests.jsonl").open("w") as stream:
        for i, source in enumerate(source_photos()):
            high, low = image_pair(source)
            name = f"{i:03d}.png"
            high.save(output / "reference" / name)
            low.save(output / "input" / name)
            stream.write(
                json.dumps(
                    {
                        "image": f"/outputs/input/{name}",
                        "seed": 42 + i,
                        "output": f"/outputs/upscaled/{name}",
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    prepare(Path("/outputs"))
