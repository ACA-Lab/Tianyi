"""Generate a 480p LongCat-Video clip on one MetaX C500."""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from longcat_video.context_parallel import context_parallel_util
from torchvision.io import write_video

from tianyi.models.longcat_video.infer import load_pipeline
from tianyi.platforms.MUXI_C500.longcat_video.width import configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/outputs/longcat_video.mp4")
    )
    args = parser.parse_args()

    config_path = (
        Path(__file__).resolve().parents[3] / "models/longcat_video/config.json"
    )
    config = json.loads(config_path.read_text())
    torch.cuda.set_device(0)
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=24))
    try:
        context_parallel_util.init_context_parallel(
            context_parallel_size=1, global_rank=0, world_size=1
        )
        pipe = load_pipeline(config, 0)
        configure(pipe.dit.eval())
        generator = torch.Generator(device=pipe.device).manual_seed(args.seed)
        with torch.inference_mode():
            frames = pipe.generate_t2v(
                prompt=args.prompt, generator=generator, **config["sampling"]
            )[0]
        video = (torch.from_numpy(np.array(frames)) * 255).clamp(0, 255).to(torch.uint8)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_video(
            str(args.output),
            video,
            fps=config["fps"],
            video_codec="libx264",
            options={"crf": "18"},
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
