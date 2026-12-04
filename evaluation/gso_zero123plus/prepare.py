"""Download the public GSO render archive and prepare the 100 frozen inputs."""

import json
from pathlib import Path
from zipfile import ZipFile

from evaluation.gso_registered_data import rendering_archive, save_checked

FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare(output):
    fixtures = json.loads(FIXTURES.read_text())
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    with (
        ZipFile(rendering_archive()) as archive,
        (output / "requests.jsonl").open("w") as requests,
    ):
        for fixture in fixtures:
            name = fixture["id"] + ".png"
            image = inputs / name
            save_checked(image, archive.read(fixture["member"]), fixture["sha256"])
            request = {
                "image": str(image),
                "seed": fixture["seed"],
                "output": str(output / "grids" / name),
            }
            requests.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(Path("/outputs"))
