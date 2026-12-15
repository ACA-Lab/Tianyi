"""Run NextStep-1-Large-Edit on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.nextstep_1_large_edit import infer

if __name__ == "__main__":
    run_cli(
        partial(infer.load_pipeline, trust_remote_code=True),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
