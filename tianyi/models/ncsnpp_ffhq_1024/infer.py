from pathlib import Path

from diffusers import ScoreSdeVePipeline, ScoreSdeVeScheduler

from tianyi.models.unconditional_ddpm import run_cli

if __name__ == "__main__":
    run_cli(
        Path(__file__).with_name("config.json"),
        pipeline_class=ScoreSdeVePipeline,
        scheduler_class=ScoreSdeVeScheduler,
    )
