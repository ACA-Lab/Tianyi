"""Generate a captioned video from 33 ordered pose maps."""

import argparse
from pathlib import Path

from tianyi.models.ltx097_pose_control import infer
from tianyi.platforms.Ascend_910B.ltx_control import control_nodes


def generate(requests):
    nodes = [
        Path("/opt/tianyi/ltx-workflow-nodes/LTXVideo"),
        Path(infer.__file__).parent / "nodes/pose_frames.py",
    ]
    with control_nodes(infer, nodes):
        infer.generate(requests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=1121)
    parser.add_argument("--output", type=Path, required=True)
    generate([vars(parser.parse_args())])


if __name__ == "__main__":
    main()
