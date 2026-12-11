"""Generate with the Flex.2 ComfyUI graph on MLU590."""

import sys
from pathlib import Path
from typing import List, get_args, get_origin, get_type_hints

from tianyi.models.flex2_preview.infer import main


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


if __name__ == "__main__":
    main(Path("/opt/tianyi/flex2-preview/comfy"), configure_device)
