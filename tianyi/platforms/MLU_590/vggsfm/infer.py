"""Reconstruct sparse COLMAP cameras and points with VGGSfM on MLU590."""

import argparse
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from mlu_mha import configure

from tianyi.models.vggsfm.infer import load_runner as load_vggsfm
from tianyi.models.vggsfm.infer import reconstruct as reconstruct_scene


def load_runner(scene):
    torch.mlu.set_device(0)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = False
    configure()
    return load_vggsfm(scene)


@torch.no_grad()
def reconstruct(runner, scene, output):
    reconstruct_scene(runner, scene, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", required=True, type=Path, help="Directory containing images/"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    reconstruct(load_runner(args.scene), args.scene, args.output_dir)


if __name__ == "__main__":
    main()
