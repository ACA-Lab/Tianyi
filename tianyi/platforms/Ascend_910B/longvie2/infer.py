"""Generate LongVie2 clips with a fixed DiT memory budget on Ascend."""

from tianyi.models.longvie2.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu", persistent_params=16_000_000_000)
