"""Generate images with Ideogram 4 FP8."""

from pathlib import Path

from diffusers import FlowMatchEulerDiscreteScheduler

from tianyi.models.ideogram4_native import run_cli


def configure(pipe, config, sampling):
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"])
    steps = sampling["num_steps"]
    scheduler.set_timesteps(steps, device="cpu")
    sigmas = scheduler.sigmas

    def native_time(interval):
        index = (interval * steps).round().long().cpu()
        return (1.0 - sigmas[steps - index]).to(interval.device)

    sampling["schedule"] = native_time


if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__, configure)
