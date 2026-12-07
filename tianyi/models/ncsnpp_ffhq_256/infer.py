from pathlib import Path

from diffusers import ScoreSdeVePipeline, ScoreSdeVeScheduler

from tianyi.models.unconditional_ddpm import run_cli


def main(*, device="cuda"):
    run_cli(
        Path(__file__).with_name("config.json"),
        device=device,
        pipeline_class=ScoreSdeVePipeline,
        scheduler_class=ScoreSdeVeScheduler,
    )


if __name__ == "__main__":
    main()
