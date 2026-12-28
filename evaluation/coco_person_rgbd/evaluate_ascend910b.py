"""Score LDM3D-4C on 100 COCO captions using CPU CLIP ViT-L/14."""

import argparse
from pathlib import Path

import torch

from evaluation.coco_person_rgbd.score import evaluate
from tianyi.platforms.Ascend_910B.ldm3d_4c import infer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/ldm3d_4c"))
    torch.set_num_threads(6)
    evaluate(infer, parser.parse_args().output_dir, "cpu")
