"""Download the metadata, actions and videos for the fixed Open-H test subset."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

FIXTURES = Path(__file__).with_name("fixtures.json")


def main():
    spec = json.loads(FIXTURES.read_text())
    procedure = spec["procedure"]
    output = Path("/outputs/dataset")
    snapshot_download(
        **spec["dataset"],
        local_dir=output,
        allow_patterns=[f"{procedure}/{row['path']}" for row in spec["files"]],
    )
    for row in spec["files"]:
        path = output / procedure / row["path"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != row["sha256"]:
            raise ValueError(
                f"Open-H asset differs from the evaluated revision: {path}"
            )


if __name__ == "__main__":
    main()
