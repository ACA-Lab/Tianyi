"""Score saved C500 FlashHead clips with the TalkVid CPU SyncNet scorer."""

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/soulx_flashhead/talkvid-muxic500"),
    )
    clips = parser.parse_args().output_dir.resolve()
    scores = clips / "syncnet"
    scores.mkdir(parents=True, exist_ok=True)
    with (
        Path(__file__).with_name("fixtures.csv").open() as fixtures,
        (scores / "requests.jsonl").open("w") as requests,
    ):
        for position, row in enumerate(csv.DictReader(fixtures)):
            request = {
                "test_row": int(row["test_row"]),
                "seed": 42 + position,
                "output": f"/assets/{position:03d}/generated.mp4",
            }
            print(json.dumps(request), file=requests)

    env = {
        **os.environ,
        "TIANYI_ASSET_DIR": str(clips),
        "TIANYI_OUTPUT_DIR": str(scores),
        "TIANYI_MUXI_OMP_NUM_THREADS": "8",
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/syncnet:/opt/tianyi/flashhead/deps",
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.talkvid_syncnet._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
