"""Generate videos with one of the four CogVideoX-Fun V1.1 reward adapters."""

import argparse
import json
from pathlib import Path

from tianyi.models.cogvideox_fun_inpaint import generate_requests
from tianyi.models.video_diffusion import parse_video_requests


def main(*, device=None):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=config["vbench_variants"], required=True)
    args, requests = parse_video_requests(parser)
    selected = config["vbench_variants"][args.variant]
    config["checkpoint"] = config["bases"][selected["base"]]
    config["adapter"] = {**config["reward"], "filename": selected["filename"]}
    generate_requests(config, requests, image_conditioned=False, device=device)


if __name__ == "__main__":
    main()
