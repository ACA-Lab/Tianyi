"""Inpaint an image with Flex.2 Preview on MLU590."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, get_args, get_origin, get_type_hints

from tianyi.models.flex2_preview.infer import generate_image, load_pipeline
from tianyi.models.flex2_preview_inpaint.infer import stage_inputs
from tianyi.models.image_to_image import read_requests

MODEL = Path(__file__).resolve().parents[3] / "models/flex2_preview_inpaint"


def configure_device():
    sys.modules["triton"] = None
    import torch

    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()

    infer_schema = torch.library.infer_schema

    def infer_list_schema(function, *, mutates_args, **kwargs):
        for name, annotation in get_type_hints(function).items():
            if get_origin(annotation) is list:
                (element,) = get_args(annotation)
                function.__annotations__[name] = List[element]
        return infer_schema(function, mutates_args=mutates_args, **kwargs)

    torch.library.infer_schema = infer_list_schema


def main():
    requests = read_requests(__doc__)
    config = json.loads((MODEL / "config.json").read_text())
    with TemporaryDirectory(prefix="flex2-") as temporary:
        work = Path(temporary)
        pipeline = load_pipeline(
            config,
            directory=work,
            comfy_root=Path("/opt/tianyi/flex2-preview/comfy"),
            configure_device=configure_device,
            workflow=MODEL / "workflow.json",
        )
        _, graph, _ = pipeline
        for index, request in enumerate(requests):
            source, mask = stage_inputs(work / "input", request, index)
            graph["11"]["inputs"]["image"] = source
            graph["12"]["inputs"]["image"] = mask
            result = generate_image(pipeline, request["prompt"], seed=request["seed"])
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            result.save(output)


if __name__ == "__main__":
    main()
