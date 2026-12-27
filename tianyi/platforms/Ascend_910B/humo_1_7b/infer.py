"""Generate a video from text, an image and audio with HuMo on Ascend 910B."""

from tianyi.models.humo_1_7b.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu:0")
