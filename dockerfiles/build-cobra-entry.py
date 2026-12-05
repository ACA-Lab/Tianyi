"""Extract Cobra's model functions from its Gradio app."""

import ast
import sys
from pathlib import Path

FUNCTIONS = {
    "get_rate",
    "fix_random_seeds",
    "process_multi_images",
    "extract_lines",
    "extract_line_image",
    "colorize_image",
}
IMPORTS = """import random
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw
from torchvision import transforms
from cobra_utils.utils import process_image, process_image_Q_varres, process_image_ref_varres

weight_dtype = torch.float16
transform = transforms.Compose([
    transforms.ToTensor(), transforms.Normalize([.5] * 3, [.5] * 3)
])
"""


def headless(node):
    lines = ast.unparse(node).splitlines()
    text = "\n".join(line for line in lines if not line.lstrip().startswith("gr.Info("))
    if node.name == "extract_lines":
        text = text.replace("torch.from_numpy(patch).cuda()", "torch.from_numpy(patch)")
    return text


def main():
    root = Path(sys.argv[1])
    app = ast.parse((root / "app.py").read_text())
    code = [IMPORTS]
    for node in app.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
            code.append(headless(node))
        elif isinstance(node, (ast.Assign, ast.AugAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name) and target.id == "ratio_list":
                code.append(ast.unparse(node))
    out = root / "cobra_native.py"
    source = "\n\n".join(code) + "\n"
    compile(source, str(out), "exec")
    out.write_text(source)


if __name__ == "__main__":
    main()
