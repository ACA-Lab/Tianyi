"""Run the prompt enhancer in a CPU process separate from the ComfyUI denoiser."""

import os
import subprocess
import sys
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory

import folder_paths
import torch
from comfy.text_encoders.llama import Ministral3_3B

NODE_CLASS_MAPPINGS = {}
generate_args = signature(Ministral3_3B.generate)


def generate(self, *args, **kwargs):
    params = generate_args.bind(self, *args, **kwargs).arguments
    del params["self"]
    if not params.pop("do_sample"):
        raise ValueError("The ERNIE prompt enhancer requires sampling")
    params["stop_tokens"] = self.model.config.stop_tokens
    params["embeds"] = params["embeds"].detach().to("cpu", torch.bfloat16).contiguous()
    params["checkpoint"] = folder_paths.get_full_path_or_raise(
        "text_encoders", "ernie-image-prompt-enhancer.safetensors"
    )
    with TemporaryDirectory() as tmp:
        job = Path(tmp) / "prompt.pt"
        torch.save(params, job)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            MACA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="6",
            ERNIE_PROMPT=str(job),
        )
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "tianyi.platforms.MUXI_C500.ernie_image_q4_k_m.enhance",
                "--cpu",
            ],
            env=env,
            check=True,
        )
        return torch.load(job, weights_only=True)


Ministral3_3B.generate = generate
