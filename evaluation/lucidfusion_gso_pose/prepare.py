"""Recover the archived four-view GSO inputs from IBRNet's public RGB-D renders."""

import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from evaluation.gso_registered_data import rendering_archive, save_checked

FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare(output):
    fixtures = json.loads(FIXTURES.read_text())
    with (
        ZipFile(rendering_archive()) as archive,
        (output / "requests.jsonl").open("w") as requests,
    ):
        for row in fixtures:
            folder = output / "dataset" / row["id"]
            (folder / "images").mkdir(parents=True, exist_ok=True)
            (folder / "masks").mkdir(exist_ok=True)
            for slot, view in enumerate(row["views"]):
                key = row["object"]
                frame = f"{view['frame']:06}.png"
                rgb = archive.read(f"{key}/rgb/{frame}")
                save_checked(folder / f"images/{slot:02}.png", rgb, view["rgb_sha256"])
                depth = archive.read(f"{key}/depth/{frame}")
                save_checked(
                    folder / f"depth_{slot:02}.png", depth, view["depth_sha256"]
                )
                with Image.open(io.BytesIO(depth)) as image:
                    mask = (np.asarray(image) > 0).astype(np.uint8) * 255
                Image.fromarray(mask).save(folder / f"masks/{slot:02}.png")
                for component in ("pose", "intrinsics"):
                    member = f"{key}/{component}/{view['frame']:06}.txt"
                    with archive.open(member) as stream:
                        camera = np.loadtxt(stream).reshape(16)
                    text = io.StringIO()
                    np.savetxt(text, camera)
                    save_checked(
                        folder / f"{component}_{slot:02}.txt",
                        text.getvalue().encode(),
                        view[f"{component}_sha256"],
                    )
            request = {
                "views": str(folder),
                "output": str(output / "pointmaps" / f"{row['id']}.npz"),
                "seed": row["seed"],
            }
            requests.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(Path("/outputs"))
