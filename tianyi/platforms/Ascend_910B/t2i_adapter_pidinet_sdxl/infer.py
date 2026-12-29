"""Generate an image from PiDiNet edges with SDXL on Ascend 910B."""

from functools import partial
from pathlib import Path

from tianyi.models.t2i_adapter_pidinet_sdxl import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    load = partial(infer.load_components, device="npu:0")
    with cpu_generator():
        infer.run_cli(load, infer.generate, config, __doc__)
