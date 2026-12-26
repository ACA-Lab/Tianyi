from functools import partial

from diffusers import StableDiffusionControlNetPipeline, UniPCMultistepScheduler

from tianyi.models.sd15_brightness_controlnet.infer import grayscale
from tianyi.models.sd15_controlnet.model import edit, load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.controlnet_edit import main, move_to_npu


def configure(pipe):
    move_to_npu(pipe)
    pipe.enable_attention_slicing()


if __name__ == "__main__":
    loader = partial(
        load_pipeline,
        pipeline_class=StableDiffusionControlNetPipeline,
        scheduler_class=UniPCMultistepScheduler,
        configure_offload=configure,
    )
    with fp32_attention():
        main(
            "sd15_brightness_controlnet", loader, partial(edit, prepare_image=grayscale)
        )
