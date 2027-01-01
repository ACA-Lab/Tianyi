"""Extract three frozen IBRNet renderings of GSO Tableware Set."""

from pathlib import Path
from zipfile import ZipFile

from evaluation.gso_registered_data import rendering_archive

OBJECT = "google_scanned_objects/5pYaaCZLC4v"
VIEWS = ((0, "input.png"), (25, "target_02.png"), (245, "target_03.png"))


def main():
    directory = Path("/outputs/fixture")
    directory.mkdir(exist_ok=True)
    with ZipFile(rendering_archive()) as archive:
        for view, filename in VIEWS:
            rgb = archive.read(f"{OBJECT}/rgb/{view:06d}.png")
            (directory / filename).write_bytes(rgb)


if __name__ == "__main__":
    main()
