"""Edit DAVIS clips on Ascend and compute CLIP similarities on CPU."""

from evaluation.davis_vidtome.score import main

if __name__ == "__main__":
    main(model_package="tianyi.platforms.Ascend_910B", device="cpu")
