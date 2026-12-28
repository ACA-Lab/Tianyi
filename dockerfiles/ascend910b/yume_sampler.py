"""Keep Yume's image sampler and CLI without importing FastVideo training modules."""

import ast
import sys
from pathlib import Path

IMPORTS = """import argparse
import gc
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.utils import export_to_video
from diffusers.video_processor import VideoProcessor
from PIL import Image

from tianyi.platforms.Ascend_910B.yume_5b_720p.infer import generate

main_print = print
"""


def prepare(path):
    functions = {
        "scale",
        "save_video",
        "get_sampling_sigmas",
        "tensor_to_pil",
        "create_scaled_videos",
        "sample_one",
    }
    tree = ast.parse(path.read_text())
    sampler = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in functions
    ]
    cli = tree.body[-1]
    if len(sampler) != len(functions) or ast.unparse(cli.body[-1]) != "main(args)":
        raise ValueError("Unexpected Yume-5B sampler or command line")
    cli.body[-1] = ast.parse("generate(args, create_scaled_videos, sample_one)").body[0]
    code = ast.unparse(ast.Module(body=[*sampler, cli], type_ignores=[]))
    path.write_text(IMPORTS + "\n" + code + "\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
