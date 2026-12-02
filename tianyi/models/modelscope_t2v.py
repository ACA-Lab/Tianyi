"""Load the ModelScope text-to-video pipeline and its DPM-Solver scheduler."""

from diffusers import DPMSolverMultistepScheduler, TextToVideoSDPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline as load_checkpoint


def load_pipeline(config):
    pipe = load_checkpoint(config, pipeline_class=TextToVideoSDPipeline)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe
