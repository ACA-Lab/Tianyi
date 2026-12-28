"""Run VideoCrafter2 in FP32 on Ascend 910B."""

from functools import partial

from tianyi.models.videocrafter2 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    infer.main(load=partial(infer.load_model, device="npu:0"))
