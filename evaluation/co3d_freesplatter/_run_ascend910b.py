"""Score CO3D pose pairs with FreeSplatter-S in FP32."""

from evaluation.co3d_freesplatter.score import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu")
