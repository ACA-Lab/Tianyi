"""Generate videos with FastWan2.2 TI2V-5B FullAttn on MLU590."""

from pathlib import Path

from tianyi.models.fastwan_dmd import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(
        Path(__file__).resolve().parents[3]
        / "models/fastwan22_ti2v_5b_fullattn/config.json",
        __doc__,
        attention_backend="TORCH_SDPA",
    )
