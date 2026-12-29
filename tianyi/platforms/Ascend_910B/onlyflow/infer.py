"""Generate OnlyFlow clips from a reference frame and CPU motion estimates."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from onlyflow.models.flow_adaptor import FlowEncoder
from PIL import Image

from tianyi.models.onlyflow.infer import load_pipeline, render
from tianyi.platforms.Ascend_910B.device import use_fp32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir="/outputs") as directory:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tianyi.platforms.Ascend_910B.onlyflow.prepare",
                args.requests,
                directory,
            ],
            env={
                **os.environ,
                "PYTHONPATH": "/opt/cpu26:/opt/sd15:/opt/tianyi/onlyflow",
                "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            },
            check=True,
        )
        torch.set_num_threads(8)
        use_fp32()
        # Diffusers queries the first module's device when the pipeline is resident.
        FlowEncoder.device = property(lambda self: next(self.parameters()).device)
        pipe = load_pipeline("npu:0", offload=False)
        for index, line in enumerate(args.requests.read_text().splitlines()):
            path = Path(directory) / f"{index}.pt"
            reference, flow = torch.load(path, weights_only=True, map_location="cpu")
            render(pipe, Image.fromarray(reference.numpy()), flow, json.loads(line))


if __name__ == "__main__":
    main()
