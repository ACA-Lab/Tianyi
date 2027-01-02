"""Generate illustrations with Counterfeit V2.5 on MetaX C500."""

from pathlib import Path

from tianyi.models.counterfeit_v2_5 import infer
from tianyi.platforms.MUXI_C500._sd15_projections import load_tiled_pipeline

if __name__ == "__main__":
    infer.run_cli(
        load_tiled_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
