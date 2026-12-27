"""Score the WorldGen cabin panorama on Ascend 910B."""

from evaluation.worldgen_gpteval3d.evaluate import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(
        inference="tianyi.platforms.Ascend_910B.worldgen_panorama.infer", device="npu:0"
    )
