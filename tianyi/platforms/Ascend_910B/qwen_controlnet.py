"""Stage Qwen conditioning before loading the ControlNet and denoiser."""

import torch
from diffusers import QwenImageControlNetModel

from tianyi.models.modelscope_files import download_files
from tianyi.platforms.Ascend_910B.qwen_edit import run_staged


def main(name, pipeline, edit):
    def load(config):
        control = config["controlnet"]
        controlnet = QwenImageControlNetModel.from_pretrained(
            control["repo_id"], revision=control["revision"], torch_dtype=torch.bfloat16
        )
        base = config["base"]
        if "files" in base:
            path = download_files(**base)
            options = {"local_files_only": True}
        else:
            path = base["repo_id"]
            options = {"revision": base["revision"]}
        return pipeline.from_pretrained(
            path, controlnet=controlnet, torch_dtype=torch.bfloat16, **options
        )

    torch.set_num_threads(4)
    run_staged(name, load, edit)
