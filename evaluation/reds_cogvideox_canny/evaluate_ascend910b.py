"""Score CogVideoX Canny ControlNet on REDS with one Ascend 910B."""

from evaluation.reds_cogvideox_canny.evaluate import main
from tianyi.platforms.Ascend_910B.cogvideox_canny_controlnet.infer import run

if __name__ == "__main__":
    run(main)
