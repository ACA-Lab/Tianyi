"""Fill the frames between two Wan2.1 VACE keyframes on Ascend 910B."""

from tianyi.models.wan21_vace_1_3b.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu:0")
