"""Generate images with HimawariMix v8 on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.himawari_mix_v8 import infer

if __name__ == "__main__":
    infer.run_cli(
        partial(
            infer.load_embedded_single_file,
            scheduler_class=infer.PNDMScheduler,
            upcast_vae=False,
        ),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
