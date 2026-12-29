"""Read source clips and run RAFT with the CPU build of TorchVision."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from tianyi.models.onlyflow.flow import extract_flow, load_raft, read_source


def prepare(requests, directory):
    torch.set_num_threads(8)
    raft = load_raft()
    for index, line in enumerate(requests.read_text().splitlines()):
        reference, clip = read_source(json.loads(line)["video"])
        flow = extract_flow(raft, clip)
        torch.save(
            (torch.from_numpy(np.array(reference)), flow), directory / f"{index}.pt"
        )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
