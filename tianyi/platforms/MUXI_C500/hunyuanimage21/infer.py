"""Generate a 2K image with HunyuanImage 2.1 FP8 on MetaX C500."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.hunyuanimage21 import infer

if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        infer.run_cli(
            partial(infer.load_pipeline, root=Path(directory)),
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=infer.generate,
        )
