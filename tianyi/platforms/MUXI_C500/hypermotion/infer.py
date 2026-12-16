"""Animate a portrait with HyperMotion on MetaX C500."""

import json
from pathlib import Path

import torch

from tianyi.models.comfy_video import image_requests
from tianyi.models.hypermotion import infer

if __name__ == "__main__":
    requests = image_requests(__doc__, with_control=True)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    torch.set_num_threads(8)
    infer.generate(config, requests)
