from diffusers import DDIMScheduler

from tianyi.models.animatediff_motion_v14.infer import write_gif_timeline
from tianyi.platforms.Ascend_910B.animatediff_motion import main

if __name__ == "__main__":
    main("animatediff_motion_v14", DDIMScheduler, write_gif_timeline)
