"""Generate monochrome cartoon illustrations with Mickey 1928."""

import json
from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    bases = json.loads((Path(__file__).parents[1] / "lora_bases.json").read_text())
    base = bases[config["base"]]
    directory = snapshot_download(
        **config["base_checkpoint"], allow_patterns=list(base["checkpoint"]["files"])
    )
    pipe = DiffusionPipeline.from_pretrained(
        directory,
        torch_dtype=getattr(torch, base["torch_dtype"]),
        local_files_only=True,
        **config["load_options"],
    )
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    return pipe.to("cuda:0")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
