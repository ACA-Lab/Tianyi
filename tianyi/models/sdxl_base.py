"""Resolve the SDXL 1.0 snapshot shared by the conditioned pipelines."""

import json
from pathlib import Path

from tianyi.models.modelscope_files import download_files


def download_base():
    bases = json.loads(Path(__file__).with_name("lora_bases.json").read_text())
    return download_files(**bases["sdxl_base_1_0"]["checkpoint"])
