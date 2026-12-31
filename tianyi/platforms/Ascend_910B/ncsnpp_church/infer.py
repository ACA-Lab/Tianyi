import numpy as np

from tianyi.platforms.Ascend_910B.score_sde import main


def validate_image(image):
    pixels = np.asarray(image)
    if pixels.shape != (256, 256, 3) or pixels.std() <= 1:
        raise ValueError("Expected a nonconstant 256×256 RGB church sample")


if __name__ == "__main__":
    main("ncsnpp_church", validate_image=validate_image)
