from diffusers import DDIMScheduler

from tianyi.platforms.Ascend_910B.animatediff_motion import main

if __name__ == "__main__":
    main("animatediff_lora_tilt_down", DDIMScheduler)
