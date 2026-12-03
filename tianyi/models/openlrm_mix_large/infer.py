"""Reconstruct a colored mesh with the OpenLRM Mix-Large 1.1 DINOv2 checkpoint."""

from pathlib import Path

from huggingface_hub import snapshot_download
from openlrm.models.modeling_lrm import ModelLRM
from openlrm.utils.hf_hub import wrap_model_hub

from tianyi.models import openlrm


def load_checkpoint(config):
    weights = snapshot_download(
        **config["checkpoint"], allow_patterns=["config.json", "model.safetensors"]
    )
    return wrap_model_hub(ModelLRM).from_pretrained(
        weights, local_files_only=True, strict=True
    )


def load_model():
    return openlrm.load_model(Path(__file__).with_name("config.json"), load_checkpoint)


if __name__ == "__main__":
    openlrm.run(load_model)
