"""Generate images with NeverEnding Dream 1.22 on MLU590."""

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import apply_fp16_bias, prepare_runtime


def load_pipeline(config):
    from tianyi.models.never_ending_dream_1_22 import infer

    pipe = infer.load_pipeline(config, device="mlu:0")
    use_fp16_group_norm(pipe.unet)
    use_fp16_group_norm(pipe.vae)
    return apply_fp16_bias(pipe)


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.never_ending_dream_1_22 import infer

    run_cli(load_pipeline, infer.CONFIG, __doc__, generate=infer.generate)
