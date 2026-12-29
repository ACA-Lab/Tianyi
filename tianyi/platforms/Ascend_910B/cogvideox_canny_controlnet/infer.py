from functools import partial

from tianyi.models.cogvideox_canny_controlnet.infer import load_pipeline, main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def run(entry):
    use_fp32()
    with cpu_generator():
        entry(partial(load_pipeline, device="npu:0"))


if __name__ == "__main__":
    run(main)
