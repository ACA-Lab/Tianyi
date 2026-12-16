"""Generate an image with ChenkinNoob XL v0.5 on MLU590."""

from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    pipe = load_sdxl(config, device="mlu:0")
    use_centered_group_norm(pipe.unet)
    use_centered_group_norm(pipe.vae)
    return pipe


if __name__ == "__main__":
    run(
        "chenkinnoob_xl_v0_5",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
