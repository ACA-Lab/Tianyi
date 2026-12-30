from tianyi.models.vdo_svd_xt_1_1 import infer
from tianyi.platforms.Ascend_910B.stable_video_diffusion import run

if __name__ == "__main__":
    run(infer, prepare_condition=infer.resize_condition)
