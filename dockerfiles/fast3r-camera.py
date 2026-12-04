"""Package the author's camera pose functions without the training module."""

import ast
import sys
from pathlib import Path
from textwrap import dedent

package = Path(sys.argv[1]) / "fast3r"
source = (package / "models" / "multiview_dust3r_module.py").read_text()
lines = source.splitlines()
module = ast.parse(source)
camera_class = next(
    node
    for node in module.body
    if isinstance(node, ast.ClassDef) and node.name == "MultiViewDUSt3RLitModule"
)
camera_method = next(
    node
    for node in camera_class.body
    if isinstance(node, ast.FunctionDef) and node.name == "estimate_camera_poses"
)
helpers = [
    node
    for node in module.body
    if isinstance(node, ast.FunctionDef)
    and node.name in {"estimate_cam_pose_one_sample", "estimate_focal"}
]
imports = """import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from fast3r.dust3r.cloud_opt.init_im_poses import fast_pnp
from fast3r.dust3r.post_process import estimate_focal_knowing_depth_and_confidence_mask

log = logging.getLogger(__name__)"""
definitions = [
    dedent("\n".join(lines[node.lineno - 1 : node.end_lineno]))
    for node in [camera_method, *helpers]
]
(package / "camera_pose_api.py").write_text(
    "\n\n\n".join(["\n".join(lines[:5]), imports, *definitions]) + "\n"
)
