"""Score the generated previews against the fixed IMDB 2.0 reference subset."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .imdb_v2 import mammography_references
from .metrics import prepare_inception, score_folders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()

    protocol = json.loads(args.config.read_text())["evaluation"]
    outputs = Path("/outputs")
    generated = outputs / "generated"
    count = protocol["reference_count"]
    if {path.name for path in generated.iterdir()} != {
        f"{position:04d}.png" for position in range(count)
    }:
        raise ValueError(f"Expected {count} numbered previews in {generated}")

    with TemporaryDirectory() as directory:
        work = Path(directory)
        reference = work / "images"
        if mammography_references(reference, work) != count:
            raise ValueError(f"Expected {count} IMDB 2.0 reference images")
        prepare_inception()
        fid, kid = score_folders(
            generated,
            reference,
            batch_size=protocol["batch_size"],
            kid_seed=protocol["kid_seed"],
            use_dataparallel=False,
        )
    metrics = json.dumps(
        {"fid": fid, "kid": kid, "generated": count, "reference": count}
    )
    (outputs / "metrics.json").write_text(metrics + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
