"""Fetch the frozen DTU camera, RGB and source-depth inputs."""

import json
from pathlib import Path

from evaluation.dtu_training import fetch_dataset

if __name__ == "__main__":
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    fetch_dataset(protocol["dataset"], protocol["files"], Path("/outputs/dataset"))
