"""Estimate camera poses with SAIL-Recon on Ascend 910B."""

from tianyi.models.sail_recon.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu:0")
