"""Edit an image with StepFun's NextStep-1-Large-Edit pipeline."""

from functools import partial
from pathlib import Path

import torch
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.nextstep import load_pipeline


@torch.inference_mode()
def edit(pipe, request, sampling):
    from utils.aspect_ratio import center_crop_arr_with_buckets

    with Image.open(request["image"]) as source:
        size = sampling["hw"][0]
        condition = center_crop_arr_with_buckets(source.convert("RGB"), buckets=[size])

    with torch.autocast(torch.device(pipe.device).type, dtype=torch.bfloat16):
        output = pipe.generate_image(
            "<image>" + request["prompt"],
            images=[condition],
            seed=request["seed"],
            **(sampling | {"hw": tuple(sampling["hw"])}),
        )[0]
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    output.save(path)


def main(device="cuda:0", source=None):
    run_cli(
        partial(load_pipeline, device=device, source=source, trust_remote_code=True),
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
