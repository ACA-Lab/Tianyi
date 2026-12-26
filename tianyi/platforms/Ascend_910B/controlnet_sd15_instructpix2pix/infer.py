from functools import partial

from diffusers import StableDiffusionControlNetPipeline, UniPCMultistepScheduler

from tianyi.models.sd15_controlnet.model import edit, load_pipeline
from tianyi.platforms.Ascend_910B.controlnet_edit import main, move_to_npu

if __name__ == "__main__":
    loader = partial(
        load_pipeline,
        pipeline_class=StableDiffusionControlNetPipeline,
        scheduler_class=UniPCMultistepScheduler,
        configure_offload=move_to_npu,
    )
    main("controlnet_sd15_instructpix2pix", loader, edit)
