"""Run Stable Diffusion 2.1 Base with PNDM on MLU590."""

from types import MethodType

from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained
from tianyi.platforms.MLU_590.sdxl_philox import run


def previous_sample(self, sample, timestep, prev_timestep, model_output):
    alpha = self.alphas_cumprod[timestep]
    previous = (
        self.alphas_cumprod[prev_timestep]
        if prev_timestep >= 0
        else self.final_alpha_cumprod
    )
    scale = (previous / alpha) ** 0.5
    denominator = (
        alpha * (1 - previous) ** 0.5 + (alpha * (1 - alpha) * previous) ** 0.5
    )

    # PNDM applies the FP32 coefficients separately, rounding each result to FP16.
    scaled = (sample.float() * scale.item()).half()
    delta = (model_output.float() * (previous - alpha).item()).half()
    return scaled - (delta.float() * denominator.reciprocal().item()).half()


def load_pipeline(config):
    pipe = load_pretrained(config)
    scheduler = pipe.scheduler
    scheduler._get_prev_sample = MethodType(previous_sample, scheduler)
    return pipe


if __name__ == "__main__":
    run("stable_diffusion_2_1_base", __doc__, loader=load_pipeline)
