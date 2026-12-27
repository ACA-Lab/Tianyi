from tianyi.models.anyflow_wan_13b import infer
from tianyi.models.video_diffusion import write_truncated_video
from tianyi.platforms.Ascend_910B.anyflow import run

if __name__ == "__main__":
    run(infer, write_truncated_video)
