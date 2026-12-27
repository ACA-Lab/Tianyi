"""Reproduce the Vista Virtual KITTI 2 future-frame proxy on the frozen 15 sequences."""

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
SEQUENCES = Path(__file__).with_name("sequences.json")
URL = "https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_rgb.tar"


def prepare(output):
    sequences = json.loads(SEQUENCES.read_text())
    pending = {}
    requests = []
    for position, case in enumerate(sequences):
        folder = output / "reference" / f"{position:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        for frame, digest in enumerate(case["frames"]):
            dest = folder / f"{frame:02d}.jpg"
            if (
                not dest.is_file()
                or hashlib.sha256(dest.read_bytes()).hexdigest() != digest
            ):
                pending[f"{case['sequence']}/rgb_{frame:05d}.jpg"] = (dest, digest)
        requests.append(
            {
                "image": f"/outputs/reference/{position:02d}/00.jpg",
                "seed": 42 + position,
            }
        )

    if pending:
        with (
            urlopen(URL, timeout=120) as response,
            tarfile.open(fileobj=response, mode="r|") as archive,
        ):
            for member in archive:
                if member.name in pending:
                    dest, digest = pending.pop(member.name)
                    data = archive.extractfile(member).read()
                    if hashlib.sha256(data).hexdigest() != digest:
                        raise ValueError(f"Reference frame changed: {member.name}")
                    dest.write_bytes(data)
                    if not pending:
                        break
        if pending:
            raise ValueError(
                f"Missing {len(pending)} reference frames in Virtual KITTI 2"
            )
    (output / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")


def main(
    *,
    inference=ROOT / "tianyi/models/vista/run.sh",
    score_command=(ROOT / "scripts/run_a100.sh", "a100-cu124-vista-score", "python"),
    output_dir=ROOT / "outputs/vista/vkitti2",
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                inference,
                "--requests",
                "/outputs/requests.json",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [*score_command, "-m", "evaluation.vkitti2_future.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
