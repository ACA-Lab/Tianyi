from diffusers import EulerAncestralDiscreteScheduler

from tianyi.platforms.Ascend_910B.animatediff_motion import main

if __name__ == "__main__":
    main("animatediff_motion_v15_3", EulerAncestralDiscreteScheduler)
