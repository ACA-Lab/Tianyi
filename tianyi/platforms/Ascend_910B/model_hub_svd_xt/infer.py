from tianyi.models.model_hub_svd_xt import infer
from tianyi.platforms.Ascend_910B.stable_video_diffusion import run

if __name__ == "__main__":
    run(infer)
