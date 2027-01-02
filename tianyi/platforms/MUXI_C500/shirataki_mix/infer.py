"""Generate anime illustrations with ShiratakiMix on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.shirataki_mix import infer
from tianyi.platforms.MUXI_C500._sd15_projections import load_tiled_pipeline

if __name__ == "__main__":
    load_pipeline = partial(load_tiled_pipeline, loader=infer.load_pipeline)
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
