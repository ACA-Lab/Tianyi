"""Generate images with Grapefruit v3.1 on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.grapefruit_v3_1 import infer

if __name__ == "__main__":
    infer.run_cli(
        partial(infer.load_embedded_single_file, scheduler_class=infer.DDIMScheduler),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
