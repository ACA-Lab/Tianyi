"""Flatten a book photo with Qwen Edit 2509 on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_book_flatten import infer


def place_on_c500(pipe):
    pipe.enable_sequential_cpu_offload(gpu_id=0)


if __name__ == "__main__":
    run_cli(
        partial(infer.load_pipeline, place_pipeline=place_on_c500),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
