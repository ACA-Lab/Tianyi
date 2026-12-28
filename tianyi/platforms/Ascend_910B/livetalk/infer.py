"""Synthesize a talking portrait with LiveTalk on one Ascend 910B."""

from functools import partial

from tianyi.models.livetalk.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


def noise_source(seed, *, device, dtype):
    # The initial video and all seven causal blocks share one Philox stream.
    return partial(PhiloxNoise(seed), device=device, dtype=dtype)


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", noise_source=noise_source)
