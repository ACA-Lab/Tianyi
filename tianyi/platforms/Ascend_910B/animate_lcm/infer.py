from diffusers import LCMScheduler

from tianyi.platforms.Ascend_910B.animatediff_motion import main

if __name__ == "__main__":
    main("animate_lcm", LCMScheduler)
