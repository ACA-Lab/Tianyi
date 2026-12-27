"""Run Video-As-Prompt with the BF16 transformer resident on one Ascend 910B."""

from functools import partial
from pathlib import Path

from tianyi.models.video_as_prompt import run_cli
from tianyi.models.video_as_prompt_wan21_14b import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    load = partial(infer.load_pipeline, device="npu:0", block_offload=False)
    run_cli(Path(infer.__file__).with_name("config.json"), load, device_type="npu")
