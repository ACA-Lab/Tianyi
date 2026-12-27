"""Edit one image per instruction with OmniGen on Ascend 910B."""

from functools import partial
from pathlib import Path

from tianyi.models.omnigen_v1 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    infer.run_cli(
        partial(infer.load_pipeline, device="npu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
