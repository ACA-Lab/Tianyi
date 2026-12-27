"""Edit a full-frame mask with MIT HAN Lab's two-file INT4 FLUX.1 Fill checkpoint."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.nunchaku_flux_fill.infer import edit, load_pipeline

from . import ops

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/mit_svdq_int4_flux_fill/config.json"
    )
    run_cli(partial(load_pipeline, block_ops=ops), edit, config, __doc__)
