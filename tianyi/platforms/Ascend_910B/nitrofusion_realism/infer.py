from functools import partial

from diffusers.schedulers import scheduling_lcm

from tianyi.models.nitrofusion_realism.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    loader = partial(load_pipeline, checkpoint_device="cpu")
    main("nitrofusion_realism", loader, scheduler_module=scheduling_lcm)
