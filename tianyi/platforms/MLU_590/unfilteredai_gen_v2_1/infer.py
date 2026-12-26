"""Run UnfilteredAI Gen v2.1 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion_xl import run_pretrained

if __name__ == "__main__":
    from diffusers import EulerAncestralDiscreteScheduler

    run_pretrained(
        "unfilteredai_gen_v2_1", __doc__, scheduler=EulerAncestralDiscreteScheduler
    )
