"""Generate images with Shakker FLUX ControlNet from a photo or a depth map."""

import json
from pathlib import Path

import torch
from PIL import Image

from tianyi.models.flux_controlnet import (
    generate_with_condition,
    load_controlnet,
    load_pipeline,
)
from tianyi.models.image_to_image import read_requests
from tianyi.models.midas_depth import MidasDepth
from tianyi.models.shakker_flux_controlnet_depth import infer


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    sampling = config["sampling"]
    torch.set_num_threads(4)
    pipe = load_pipeline(load_controlnet(config["controlnet"]))
    estimate = None
    for request in requests:
        if "depth_map" in request:
            with Image.open(request["depth_map"]) as source:
                depth = source.convert("RGB")
        else:
            if estimate is None:
                estimate = MidasDepth(
                    config["depth_estimator"], attn_implementation="eager"
                )
            with Image.open(request["image"]) as source:
                depth = estimate(source.convert("RGB"))
            if "depth_output" in request:
                depth.save(request["depth_output"])

        image = generate_with_condition(
            (pipe, depth), request["prompt"], seed=request["seed"], **sampling
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


if __name__ == "__main__":
    main()
