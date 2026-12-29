"""Generate FastWan clips with the publisher's typed DMD engine and video writer."""

import json
import os
import tempfile
from pathlib import Path

from tianyi.models.video_diffusion import read_requests


def run_cli(
    config_path, description, *, offload_overrides=None, attention_backend=None
):
    rows = read_requests(description)
    config = json.loads(config_path.read_text())
    os.environ["FASTVIDEO_ATTENTION_BACKEND"] = (
        attention_backend or config["attention_backend"]
    )

    from fastvideo import VideoGenerator
    from fastvideo.api import (
        EngineConfig,
        GenerationRequest,
        GeneratorConfig,
        OffloadConfig,
        OutputConfig,
        PipelineSelection,
        SamplingConfig,
    )
    from huggingface_hub import snapshot_download

    spec = config["checkpoint"]
    snapshot = snapshot_download(**spec)
    with tempfile.TemporaryDirectory() as tmp:
        # FastVideo selects its preset using the last directory name.
        checkpoint = Path(tmp) / spec["repo_id"].split("/")[-1]
        checkpoint.symlink_to(snapshot, target_is_directory=True)
        offload = {
            "text_encoder": True,
            "pin_cpu_memory": config["pin_cpu_memory"],
            "dit": False,
            "vae": False,
        }
        offload.update(offload_overrides or {})
        engine = EngineConfig(
            num_gpus=1, use_fsdp_inference=False, offload=OffloadConfig(**offload)
        )
        pipeline = PipelineSelection(
            workload_type="t2v", experimental=config["experimental"]
        )
        generator = VideoGenerator.from_config(
            GeneratorConfig(
                model_path=str(checkpoint), engine=engine, pipeline=pipeline
            )
        )
        try:
            for row in rows:
                output = Path(row["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                request = GenerationRequest(
                    prompt=row["prompt"],
                    negative_prompt=config["negative_prompt"],
                    sampling=SamplingConfig(seed=row["seed"], **config["sampling"]),
                    output=OutputConfig(
                        output_path=str(output), save_video=True, return_frames=False
                    ),
                )
                result = generator.generate(request)
                Path(result.video_path).replace(output)
        finally:
            generator.shutdown()
