"""Generate text-to-video clips with the Bernini Renderer."""

import argparse
import json
from pathlib import Path

import torch
from bernini.cli import (
    add_common_args,
    build_pipeline,
    generation_kwargs,
    resolve_system_prompt,
    setup_logging,
)
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def main(device="cuda:0"):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    parser = add_common_args(argparse.ArgumentParser())
    parser.set_defaults(**config["sampling"])
    args = parser.parse_args([])
    args.config = snapshot_download(**config["model"])
    setup_logging()
    device = torch.device(device)
    getattr(torch, device.type).set_device(device)
    pipe = build_pipeline(args, device)
    params = generation_kwargs(args)
    system_prompt = resolve_system_prompt({"task_type": args.task_type}, args)
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        pipe(
            request["prompt"],
            output_path=str(output),
            system_prompt=system_prompt,
            **{**params, "seed": request["seed"]},
        )


if __name__ == "__main__":
    main()
