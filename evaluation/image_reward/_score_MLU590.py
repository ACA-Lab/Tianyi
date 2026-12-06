"""Evaluate ImageReward's pairwise accuracy on MLU590."""

from evaluation.image_reward.score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(model_package="tianyi.platforms.MLU_590", device="mlu:0")
