"""Estimate camera poses and focal lengths with FreeSplatter-S on Ascend 910B."""

from tianyi.models.freesplatter_scene.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu")
