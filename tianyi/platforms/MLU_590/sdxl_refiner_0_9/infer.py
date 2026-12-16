"""Generate a 1024 × 1024 image with SDXL Base and Refiner 0.9 on MLU590."""

from tianyi.models.text_to_image import generate_image
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import patch_first_draw, run


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.sdxl_refiner_0_9.infer import load_pipeline as load_sdxl

    pipeline = load_sdxl(config, device="mlu:0")
    for stage in pipeline.args:
        use_centered_group_norm(stage.unet)
        use_centered_group_norm(stage.vae)
    return pipeline


def generate(pipeline, prompt, **sampling):
    # The base and refiner each start a fresh generator at the same seed.
    base, refiner = pipeline.args
    with patch_first_draw(base), patch_first_draw(refiner):
        return generate_image(pipeline, prompt, **sampling)


if __name__ == "__main__":
    run("sdxl_refiner_0_9", __doc__, loader=load_pipeline, generate_image_fn=generate)
