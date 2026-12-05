"""Run Waifu Diffusion v1.3 on MLU590."""

import codecs
from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401
from diffusers import PNDMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    checkpoint = hf_hub_download(**config["checkpoint"])
    source = config["original_config"]
    base = Path(
        snapshot_download(
            source["repo_id"],
            revision=source["revision"],
            allow_patterns=[
                "model_index.json",
                "*/config.json",
                "tokenizer/*",
                source["filename"],
            ],
        )
    )
    scheduler = PNDMScheduler.from_config(config["scheduler"])
    # The archived Lightning checkpoint stores NumPy scalar metadata.
    metadata = [
        (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
        codecs.encode,
    ]
    with torch.serialization.safe_globals(metadata):
        pipe = StableDiffusionPipeline.from_single_file(
            checkpoint,
            config=str(base),
            original_config=str(base / source["filename"]),
            scheduler=scheduler,
            torch_dtype=torch.float16,
            local_files_only=True,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
    return pipe.to("mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "waifu_diffusion_v1_3" / "config.json", __doc__)
