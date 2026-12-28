"""Project Holo360D panoramas on CPU and sample cubemaps on Ascend 910B."""

from evaluation.holo360d_depth.score import main
from tianyi.platforms.Ascend_910B.dreamcube.infer import generate, load_model

if __name__ == "__main__":
    main(load_model, generate, projection_device="cpu")
