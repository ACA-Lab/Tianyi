"""Score MLU590 outputs against the model's fixed Clean-FID reference set."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .metrics import prepare_inception, score_folders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()

    protocol = json.loads(args.config.read_text())["evaluation"]
    outputs = Path("/outputs")
    generated = outputs / "generated"
    reference_count = protocol["reference_count"]
    generated_count = protocol.get("generated_count", reference_count)
    if {path.name for path in generated.iterdir()} != {
        f"{position:04d}.png" for position in range(generated_count)
    }:
        raise ValueError(f"Expected {generated_count} numbered images in {generated}")

    with TemporaryDirectory() as directory:
        work = Path(directory)
        reference = work / "images"
        dataset = protocol["reference"]
        if dataset == "imdb_v2":
            from .imdb_v2 import mammography_references

            count = mammography_references(reference, work)
        elif dataset == "few_shot_anime_faces":
            from ._reference import few_shot_anime_faces

            reference.mkdir()
            count = few_shot_anime_faces(reference, protocol["reference_size"])
        elif dataset == "cifar10_class0":
            from ._reference import cifar_class_test

            reference.mkdir()
            count = cifar_class_test(reference, protocol)
        else:
            raise ValueError(f"Unknown Clean-FID reference set {dataset!r}")
        if count != reference_count:
            raise ValueError(
                f"Expected {reference_count} reference images, got {count}"
            )
        prepare_inception()
        fid, kid = score_folders(
            generated,
            reference,
            batch_size=protocol["batch_size"],
            kid_seed=protocol["kid_seed"],
            use_dataparallel=False,
        )
    metrics = json.dumps(
        {"fid": fid, "kid": kid, "generated": generated_count, "reference": count}
    )
    (outputs / "metrics.json").write_text(metrics + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
