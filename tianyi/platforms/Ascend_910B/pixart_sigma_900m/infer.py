from functools import partial

from diffusers import DPMSolverMultistepScheduler, PixArtSigmaPipeline

from tianyi.models.pixart import load_pipeline
from tianyi.platforms.Ascend_910B.pixart import main

if __name__ == "__main__":
    main(
        "pixart_sigma_900m",
        partial(
            load_pipeline,
            pipeline_class=PixArtSigmaPipeline,
            scheduler_class=DPMSolverMultistepScheduler,
        ),
    )
