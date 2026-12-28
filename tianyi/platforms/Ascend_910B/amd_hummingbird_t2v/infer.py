"""Generate 26-frame Hummingbird clips on Ascend 910B."""

from functools import partial

from tianyi.models.amd_hummingbird_t2v import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_numpy_noise
from tianyi.platforms.Ascend_910B.wan import write_video


def draw(seed):
    # Only the initial draw uses the accelerator. The eight scheduler draws stay on CPU.
    return sfu_numpy_noise(seed, (1, 4, infer.FRAMES, 40, 64)).half()


if __name__ == "__main__":
    use_fp32()
    infer.main(
        loader=partial(infer.load_model, device="npu:0"), draw=draw, writer=write_video
    )
