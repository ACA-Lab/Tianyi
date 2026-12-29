from diffusers import DDIMScheduler

from tianyi.platforms.Ascend_910B.animatediff_motion import main

if __name__ == "__main__":
    main("animatediff_motion_v15_2", DDIMScheduler)
