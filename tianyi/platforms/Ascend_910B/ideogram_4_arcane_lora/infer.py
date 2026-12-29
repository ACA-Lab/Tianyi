"""Generate images with the Arcane Style LoRA for Ideogram 4 on Ascend 910B."""

from pathlib import Path

from tianyi.models.ideogram4_native import run_cli
from tianyi.models.ideogram_4_arcane_lora import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    run_cli(config, __doc__, infer.configure, device="npu:0")
