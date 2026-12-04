"""Extract the upstream inference functions without training dependencies."""

import ast
import sys
from pathlib import Path

IMPORTS = """from __future__ import annotations

import copy
import os

import torch
from diffusers import DDIMScheduler
from omegaconf import OmegaConf

from joyhallo.animate.face_animate import FaceAnimatePipeline
from joyhallo.datasets.audio_processor import AudioProcessor
from joyhallo.datasets.image_processor import ImageProcessor
from joyhallo.utils.util import tensor_to_video
"""
FUNCTIONS = ("get_noise_scheduler", "process_audio_emb", "log_validation")


def main(root):
    source = (root / "scripts/inference.py").read_text()
    definitions = {
        node.name: ast.get_source_segment(source, node)
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS
    }
    (root / "joyhallo_inference.py").write_text(
        IMPORTS + "\n\n" + "\n\n\n".join(definitions[name] for name in FUNCTIONS) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
