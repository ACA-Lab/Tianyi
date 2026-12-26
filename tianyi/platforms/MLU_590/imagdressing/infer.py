"""Transfer an unpaired garment using IMAGDressing-v1 on MLU590."""

import shutil
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

MODEL = Path(__file__).resolve().parents[3] / "models/imagdressing"
SOURCE = Path("/opt/tianyi/imagdressing/source")


def main():
    set_precision()
    with TemporaryDirectory(prefix="imagdressing-") as directory:
        source = Path(directory) / "source"
        shutil.copytree(SOURCE, source)
        sys.path.insert(0, str(source))

        from tianyi.models.imagdressing.infer import edit, load_pipeline

        run_cli(
            partial(load_pipeline, device="mlu:0"),
            partial(edit, generator_device="mlu:0"),
            MODEL / "config.json",
            __doc__,
            image_count=2,
            prompt_required=False,
        )


if __name__ == "__main__":
    main()
