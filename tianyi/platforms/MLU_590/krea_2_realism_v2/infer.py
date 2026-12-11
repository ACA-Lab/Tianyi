"""Generate images with Krea 2 Realism V2 on MLU590."""

from pathlib import Path

import diffusers_mlu  # noqa: F401
import torch
from diffusers import Krea2Pipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.krea2_native import parameter_name
from tianyi.models.lokr import merge_lokr
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.krea2_turbo_pipeline import keep_rotary_on_cpu
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/krea_2_realism_v2/config.json"
MIRROR = "pinecoresystems/Krea-2-Turbo"
REVISION = "96c087e6055513f778d2242ce6dbf97d6ac5dde2"


def load_pipeline(config):
    torch.set_num_threads(4)
    set_precision()
    base = snapshot_download(
        MIRROR, revision=REVISION, allow_patterns=config["base"]["allow_patterns"]
    )
    pipe = Krea2Pipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    merge_lokr(pipe.transformer, hf_hub_download(**config["adapter"]), parameter_name)
    keep_rotary_on_cpu(pipe.transformer)
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
