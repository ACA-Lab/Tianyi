"""Generate images with the Qwen Image Realism adapter on one A100."""

from pathlib import Path

import torch
from diffusers import QwenImagePipeline, QwenImageTransformer2DModel
from huggingface_hub import hf_hub_download, snapshot_download
from optimum.quanto import freeze, qint8, quantize
from transformers import Qwen2_5_VLForConditionalGeneration

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    base = snapshot_download(**config["base"])
    options = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base, subfolder="text_encoder", **options
    )
    quantize(encoder, weights=qint8)
    freeze(encoder)
    transformer = QwenImageTransformer2DModel.from_pretrained(
        base, subfolder="transformer", **options
    )
    quantize(transformer, weights=qint8, exclude=["proj_out"])
    freeze(transformer)
    pipe = QwenImagePipeline.from_pretrained(
        base, text_encoder=encoder, transformer=transformer, **options
    )
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="lora"
    )
    return pipe.to("cuda")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
