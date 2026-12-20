"""Generate Yume 540p videos with three MetaX C500 cards."""

import json
import os
from pathlib import Path

from tianyi.models.video_diffusion import read_requests
from tianyi.models.yume_i2v_540p import infer

if __name__ == "__main__":
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    config["gpu_count"] = 3
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    infer.generate(requests, config)
