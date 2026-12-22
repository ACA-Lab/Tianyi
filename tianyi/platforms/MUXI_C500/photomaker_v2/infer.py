"""Generate PhotoMaker V2 portraits with MetaX C500."""

import json
from pathlib import Path

import torch
from diffusers import EulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from photomaker import PhotoMakerStableDiffusionXLPipeline

from tianyi.models import photomaker_sdxl
from tianyi.models.photomaker_v2 import infer

from . import attention, normalization, projections, spatial
from .face import FaceAnalysis
from .scheduler import install_scheduler


def load_pipeline(adapter, version):
    source = json.loads(Path(photomaker_sdxl.__file__).with_suffix(".json").read_text())
    base = photomaker_sdxl.download_files(**source)
    weights = Path(hf_hub_download(**adapter))
    pipe = PhotoMakerStableDiffusionXLPipeline.from_pretrained(
        base, torch_dtype=torch.float16, local_files_only=True
    )
    pipe.load_photomaker_adapter(
        str(weights.parent),
        subfolder="",
        weight_name=weights.name,
        trigger_word="img",
        pm_version=version,
    )
    pipe.to("cuda")
    pipe.id_encoder.to("cuda", dtype=torch.float16)
    projections.fuse_adapter(pipe)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    install_scheduler(pipe.scheduler)
    projections.install(pipe)
    spatial.install(pipe)
    normalization.install(pipe)
    attention.install(pipe)
    return pipe


if __name__ == "__main__":
    infer.FaceAnalysis2 = FaceAnalysis
    infer.load_pipeline = load_pipeline
    infer.main()
