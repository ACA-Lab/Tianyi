"""Generate videos with FastWan2.1 T2V-1.3B on MLU590."""

from pathlib import Path

from tianyi.models.fastwan_dmd import run_cli
from tianyi.platforms.MLU_590.fastwan21_t2v_1_3b.runtime import (
    configure_optional_backends,
    set_worker_precision,
)

if __name__ == "__main__":
    configure_optional_backends()
    set_worker_precision()
    run_cli(
        Path(__file__).resolve().parents[3] / "models/fastwan21_t2v_1_3b/config.json",
        __doc__,
        offload_overrides={
            "text_encoder": False,
            "dit_layerwise": False,
            "image_encoder": False,
            "lazy_module_load": False,
        },
    )
