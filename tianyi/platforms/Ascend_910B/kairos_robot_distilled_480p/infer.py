"""Generate 640 × 480 video with Kairos Robot 4B 480p Distilled on Ascend 910B."""

from pathlib import Path

from tianyi.models.kairos_robot_distilled_480p import infer
from tianyi.models.kairos_runtime import run
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    run(
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        warmup=False,
        distributed_backend="gloo",
        device="npu",
    )
