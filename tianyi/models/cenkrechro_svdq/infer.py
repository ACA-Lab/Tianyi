"""Generate images with the CenKreChro INT4 transformer."""

import json
from pathlib import Path

import torch
from accelerate import cpu_offload
from diffusers import FluxPipeline
from huggingface_hub import hf_hub_download
from nunchaku import NunchakuFluxTransformer2dModel

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    source = Path(__file__).resolve().parents[1] / "lora_bases.json"
    base = json.loads(source.read_text())["flux_1_dev"]["checkpoint"]
    files = {
        name: digest
        for name, digest in base["files"].items()
        if not name.startswith("transformer/")
    }
    base_path = download_files(base["repo_id"], base["revision"], files)
    checkpoint = hf_hub_download(**config["transformer"])

    torch.cuda.set_per_process_memory_fraction(0.44, 0)
    transformer = NunchakuFluxTransformer2dModel.from_pretrained(
        checkpoint, device="cuda", torch_dtype=torch.bfloat16, offload=True
    )
    pipe = FluxPipeline.from_pretrained(
        base_path,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    for component in (pipe.text_encoder, pipe.text_encoder_2, pipe.vae):
        cpu_offload(component, execution_device=torch.device("cuda:0"))
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
