"""Generate images with TriPhaze C on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.triphaze_c import infer

if __name__ == "__main__":
    infer.run_cli(
        partial(
            infer.load_embedded_single_file,
            scheduler_class=infer.DDIMScheduler,
            upcast_vae=False,
        ),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
