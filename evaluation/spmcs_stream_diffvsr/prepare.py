"""Retrieve the frozen SPMCS low-resolution and reference frame pairs."""

import json
from pathlib import Path

import requests

from evaluation.zip_members import download_member

ARCHIVE = "https://research-1256631708.cos.ap-guangzhou.myqcloud.com/shared_files/spmc_videosr_test_set.zip"
REFERER = "https://github.com/jiangsutx/SPMC_VideoSR"


def records():
    path = Path(__file__).with_name("frames.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare(output):
    with requests.Session() as session:
        session.headers["Referer"] = REFERER
        for row in records():
            for role in ("input", "reference"):
                path = str(Path(role, row["sequence"], row["frame"]))
                download_member(session, ARCHIVE, path, row[role], output)


if __name__ == "__main__":
    prepare(Path("/outputs"))
