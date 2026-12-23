"""Apply StudioGhibli.Redmond V2 to SDXL Base 1.0."""

import json
from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import generate_image, run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    bases = json.loads((CONFIG.parents[1] / "lora_bases.json").read_text())
    base = bases[config["base"]]
    model = snapshot_download(
        **config["base_checkpoint"], allow_patterns=list(base["checkpoint"]["files"])
    )
    pipe = DiffusionPipeline.from_pretrained(
        model, torch_dtype=torch.float16, local_files_only=True
    )
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    return pipe.to("cuda:0"), config["prompt_suffix"]


def generate(model, prompt, **sampling):
    pipe, suffix = model
    return generate_image(pipe, prompt + suffix, **sampling)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
