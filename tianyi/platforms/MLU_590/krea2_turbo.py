"""Load the publisher's Krea 2 Turbo Diffusers files from ModelScope."""

import json
from pathlib import Path

from tianyi.models.modelscope_files import download_files


def download_turbo():
    source = json.loads(Path(__file__).with_suffix(".json").read_text())
    return download_files(**source)
