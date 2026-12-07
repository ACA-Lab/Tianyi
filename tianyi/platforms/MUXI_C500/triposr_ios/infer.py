"""Reconstruct a PLY mesh with TripoSR-iOS on MetaX C500."""

import torch

from tianyi.models.triposr_ios.infer import checkpoint_dir, main
from tianyi.platforms.MUXI_C500.triposr_ios.onnx_graph import OnnxGraph


def load_model():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    directory = checkpoint_dir()
    return [
        OnnxGraph(directory / f"triposr_{name}.onnx", "cuda")
        for name in ("encoder", "decoder")
    ]


if __name__ == "__main__":
    main(load_model)
