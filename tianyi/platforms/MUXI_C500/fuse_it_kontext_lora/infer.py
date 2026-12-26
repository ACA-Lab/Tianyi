"""Edit an image with Fuse It Kontext LoRA on MetaX C500."""

from functools import partial
from itertools import chain
from pathlib import Path

import torch

from tianyi.models.fuse_it_kontext_lora import infer as a100
from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.kohya import load_kohya_pipeline
from tianyi.models.kontext_dev.model import edit


@torch.no_grad()
def materialize_base(pipe):
    # The MACA offload path needs owned CPU storage for mmap-backed weights.
    seen = set()
    for component in pipe.components.values():
        if isinstance(component, torch.nn.Module):
            for tensor in chain(component.parameters(), component.buffers()):
                if id(tensor) not in seen:
                    tensor.data = tensor.detach().clone()
                    seen.add(id(tensor))


if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(
        partial(load_kohya_pipeline, prepare_base=materialize_base),
        edit,
        Path(a100.__file__).with_name("config.json"),
        __doc__,
    )
