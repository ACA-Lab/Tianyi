"""Run StableDelight's YOSO predictor on one Ascend 910B."""

from tianyi.models.yoso_delight.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu")
