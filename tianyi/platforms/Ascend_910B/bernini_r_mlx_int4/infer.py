"""Generate a video with Bernini-R MLX INT4 on Ascend 910B."""

from pathlib import Path

from tianyi.models.bernini_r_mlx_bf16.infer import main
from tianyi.models.bernini_r_mlx_int4 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(Path(infer.__file__).with_name("config.json"), __doc__, device="npu:0")
