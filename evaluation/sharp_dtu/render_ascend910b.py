"""Render and score the held-out DTU view on CPU."""

from pathlib import Path

import torch

from evaluation.sharp_dtu.score import score
from tianyi.platforms.Ascend_910B.apple_sharp.rasterizer import render

if __name__ == "__main__":
    torch.set_num_threads(4)
    score(Path("/outputs"), device="cpu", render_view=render)
