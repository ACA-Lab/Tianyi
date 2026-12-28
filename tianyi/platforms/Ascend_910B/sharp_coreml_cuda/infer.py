"""Predict a Gaussian PLY with the SHARP CoreML companion on Ascend 910B."""

from tianyi.models.sharp_coreml_cuda.infer import main
from tianyi.platforms.Ascend_910B.apple_sharp.infer import configure, predict

if __name__ == "__main__":
    main(device=configure(), predict_image=predict)
