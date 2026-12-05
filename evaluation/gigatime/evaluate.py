"""Evaluate GigaTIME on the author's 50 paired H&E and COMET patches."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
URL = "https://www.dropbox.com/scl/fi/8ampg43fs2yowt9y6vvr1/sample_test_data.zip?dl=1&rlkey=bkg4w183qnvkh2dudqy3d8lsg"
SHA256 = "cd1212b361f7bfe4f7f01779a59f437c691fd43a684d7b5f584c37bf7d0e2601"
PREFIX = "sample_test_data/data/"


def check_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != SHA256:
        raise ValueError(f"Unexpected contents in the official test archive: {path}")


def verified_archive(path):
    if path.is_file():
        check_digest(path)
    else:
        with TemporaryDirectory(dir=path.parent) as directory:
            downloaded = Path(directory) / path.name
            urlretrieve(URL, downloaded)
            check_digest(downloaded)
            downloaded.replace(path)
    return ZipFile(path)


def image_members(archive):
    return sorted(
        name
        for name in archive.namelist()
        if name.startswith(PREFIX) and name.endswith("_he.png")
    )


def prepare(output):
    inputs = output / "inputs"
    inputs.mkdir(exist_ok=True)
    with verified_archive(output / "sample_test_data.zip") as archive:
        names = image_members(archive)
        if len(names) != 50:
            raise ValueError(f"Expected 50 test patches, found {len(names)}")
        for name in names:
            (inputs / Path(name).name).write_bytes(archive.read(name))
    return [f"/outputs/inputs/{Path(name).name}" for name in names]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gigatime"))
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    images = prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/models/gigatime/run.sh",
            "--image",
            *images,
            "--output-dir",
            "/outputs/predictions",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.gigatime._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
