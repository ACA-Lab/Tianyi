"""Load the native LightX2V sampler for Wan2.1 video generation."""

from huggingface_hub import snapshot_download
from lightx2v import LightX2VPipeline


def load_pipeline(config):
    pipe = LightX2VPipeline(
        model_path=snapshot_download(**config["checkpoint"]),
        model_cls="wan2.1",
        task=config["task"],
    )
    pipe.enable_offload(**config["offload"])
    pipe.create_generator(**config["sampling"])
    return pipe
