"""Animate 33 ordered body-pose maps with LTX-Video 0.9.7 on MetaX C500."""

import argparse
from pathlib import Path

from tianyi.models.ltx097_pose_control.infer import generate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=1121)
    parser.add_argument("--output", type=Path, required=True)
    generate([vars(parser.parse_args())])
