"""Generate Cosmos Predict2 videos and retain native prompt refusals."""

import argparse
import json
from pathlib import Path

import torch
from diffusers.utils import load_image
from huggingface_hub import snapshot_download

from tianyi.models.cosmos_predict2_guardrail import load_guardrail
from tianyi.models.video_diffusion import parse_video_requests, write_video


def run_cli(pipeline_type, place_pipeline, config_path, description):
    parser = argparse.ArgumentParser(description=description)
    args, requests = parse_video_requests(parser, image_conditioned=True)
    config = json.loads(config_path.read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    pipe = pipeline_type.from_pretrained(
        checkpoint,
        safety_checker=load_guardrail(),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    place_pipeline(pipe)

    with torch.inference_mode():
        for row in requests:
            output = Path(row["output"])
            refusal = output.with_suffix(".refusal.txt")
            output.parent.mkdir(parents=True, exist_ok=True)
            try:
                frames = pipe(
                    image=load_image(str(row["image"])),
                    prompt=row["prompt"],
                    generator=torch.Generator().manual_seed(row["seed"]),
                    **config["sampling"],
                ).frames[0]
            except ValueError as error:
                if args.requests is None or not str(error).startswith(
                    f"Cosmos Guardrail detected unsafe text in the prompt: {row['prompt']}."
                ):
                    raise
                pipe.safety_checker.to("cpu")
                output.unlink(missing_ok=True)
                refusal.write_text(str(error) + "\n")
                continue
            write_video(frames, output, fps=config["sampling"]["fps"])
            refusal.unlink(missing_ok=True)
