from functools import partial

from diffusers import DDIMScheduler, StableDiffusionControlNetInpaintPipeline

from tianyi.models.controlnet_sd15_inpaint.infer import full_frame_inputs
from tianyi.models.sd15_controlnet.model import edit, load_pipeline
from tianyi.platforms.Ascend_910B.controlnet_edit import main, move_to_npu

if __name__ == "__main__":
    loader = partial(
        load_pipeline,
        pipeline_class=StableDiffusionControlNetInpaintPipeline,
        scheduler_class=DDIMScheduler,
        configure_offload=move_to_npu,
    )
    main(
        "controlnet_sd15_inpaint", loader, partial(edit, extra_inputs=full_frame_inputs)
    )
