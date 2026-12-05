"""Run Paragon V1.0 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run

if __name__ == "__main__":
    from diffusers import EulerAncestralDiscreteScheduler

    run("paragon_v1_0", __doc__, scheduler=EulerAncestralDiscreteScheduler)
