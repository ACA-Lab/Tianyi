from functools import partial

from diffusers import DPMSolverMultistepScheduler, PixArtAlphaPipeline

from tianyi.models.pixart import load_pipeline
from tianyi.platforms.Ascend_910B.pixart import main

if __name__ == "__main__":
    main(
        "pixart_xl_2_1024_ms",
        partial(
            load_pipeline,
            pipeline_class=PixArtAlphaPipeline,
            scheduler_class=DPMSolverMultistepScheduler,
        ),
    )
