"""Run Juggernaut XL Lightning on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion_xl import run_pretrained

if __name__ == "__main__":
    from diffusers import EulerDiscreteScheduler

    run_pretrained("juggernaut_xl_lightning", __doc__, scheduler=EulerDiscreteScheduler)
