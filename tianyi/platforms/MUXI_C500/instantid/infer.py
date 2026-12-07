"""Generate images from a reference face and text with InstantID on MetaX C500."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.image_to_image import run_cli
from tianyi.models.instantid import infer

if __name__ == "__main__":
    with TemporaryDirectory(prefix="instantid-") as directory:
        run_cli(
            partial(infer.load_pipeline, face_root=Path(directory)),
            infer.generate,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
