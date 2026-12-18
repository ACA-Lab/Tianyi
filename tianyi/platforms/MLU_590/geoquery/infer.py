"""Render the held-out Kitchen views with GeoQuery on MLU590."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.geoquery.evaluate import prepare_scene
from tianyi.models.geoquery.infer import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/outputs/geoquery"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="kitchen-", dir=args.output.resolve()) as directory:
        scene, depths = prepare_scene(Path(directory), "mlu")
        render(scene, depths, args.output.resolve())


if __name__ == "__main__":
    main()
