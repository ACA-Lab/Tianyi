"""Generate images with 2.5D Toonimies on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.toonimies_2_5d import infer

if __name__ == "__main__":
    infer.run_cli(
        partial(infer.load_embedded_single_file, scheduler_class=infer.PNDMScheduler),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
