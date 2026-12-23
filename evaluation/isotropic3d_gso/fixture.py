"""Extract three frozen IBRNet renderings of GSO Tableware Set."""

from pathlib import Path
from zipfile import ZipFile

from evaluation.gso_registered_data import rendering_archive, save_checked

OBJECT = "google_scanned_objects/5pYaaCZLC4v"
VIEWS = (
    (
        0,
        "input.png",
        "a96c18ee39c11e03e4f5db589b91dbb9fe015c387ee8796c8feec735fc15d114",
    ),
    (
        25,
        "target_02.png",
        "932c7f62acf9c5ef43e2a5603c9953d36612fa7618146f1567ba16c96b5b48eb",
    ),
    (
        245,
        "target_03.png",
        "8edbe851c27bfe880cd5e31c1d98eb71d7776edcf75a7c588d4e3c6ad1fc6bf4",
    ),
)


def main():
    directory = Path("/outputs/fixture")
    directory.mkdir(exist_ok=True)
    with ZipFile(rendering_archive()) as archive:
        for view, filename, digest in VIEWS:
            rgb = archive.read(f"{OBJECT}/rgb/{view:06d}.png")
            save_checked(directory / filename, rgb, digest)


if __name__ == "__main__":
    main()
