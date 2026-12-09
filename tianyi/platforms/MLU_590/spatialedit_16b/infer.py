"""Edit images with SpatialEdit-16B across two MLU590 cards."""

import json
import sys
from pathlib import Path

import torch

from tianyi.models.image_to_image import read_requests
from tianyi.platforms.MLU_590.precision import set_precision

AUTHOR_EXAMPLE = Path("/opt/tianyi/spatialedit/validation/JD_Dog.jpeg")


def main():
    requests = read_requests(__doc__)
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.spatialedit_16b import infer

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    device = torch.device("mlu:0")
    torch.mlu.set_device(device)
    set_precision()
    pipeline, denormalize = infer.load(config)
    base_size = config["base_size"]

    def encode(request):
        pipeline.text_encoder.to(device)
        try:
            return infer.encode(
                pipeline, request, device, base_size, embeddings_device=device
            )
        finally:
            pipeline.text_encoder.to("cpu")

    encode(
        {
            "image": AUTHOR_EXAMPLE,
            "prompt": "Rotate the dog to show the front left side view.",
        }
    )
    torch.mlu.empty_cache()
    infer.place_denoiser(pipeline, device, second_device="mlu:1")
    for request in requests:
        prepared = encode(request)
        infer.edit(pipeline, device, request, prepared, config["sampling"], denormalize)


if __name__ == "__main__":
    main()
