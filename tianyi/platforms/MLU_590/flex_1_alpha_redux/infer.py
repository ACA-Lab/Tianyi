"""Generate FLUX.1 images from a caption and a Flex Redux reference on MLU590."""

import gc
import json
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from comfy import model_management

from tianyi.models.comfy_video import image_requests
from tianyi.models.flex_1_alpha_redux import infer


def main():
    requests = image_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    torch.backends.mlu.matmul.allow_tf32 = False
    components = infer.load_models(config["models"])
    for request in requests:
        # Leave room for SigLIP2 before loading the next reference.
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        torch.mlu.empty_cache()
        infer.generate(request, *components)
        gc.collect()
        torch.mlu.empty_cache()
        torch.mlu.synchronize()


if __name__ == "__main__":
    main()
