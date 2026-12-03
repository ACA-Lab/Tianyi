"""Sample FastHunyuan clips with Tencent’s original HunyuanVideo implementation."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    root = Path(snapshot_download(**config["checkpoint"]))
    # HunyuanVideo resolves its VAE and text-encoder paths when imported.
    os.environ["MODEL_BASE"] = str(root)
    from hyvideo.config import parse_args
    from hyvideo.inference import HunyuanVideoSampler
    from hyvideo.utils.file_utils import save_videos_grid

    sampling = config["sampling"]
    first = requests[0]
    args = parse_args(
        argv=[
            "--model-base",
            str(root),
            "--dit-weight",
            str(
                root / "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt"
            ),
            "--video-size",
            str(sampling["height"]),
            str(sampling["width"]),
            "--video-length",
            str(sampling["video_length"]),
            "--infer-steps",
            str(sampling["infer_steps"]),
            "--embedded-cfg-scale",
            str(sampling["embedded_guidance_scale"]),
            "--flow-shift",
            str(sampling["flow_shift"]),
            "--prompt",
            first["prompt"],
            "--seed",
            str(first["seed"]),
            "--flow-reverse",
            "--use-cpu-offload",
        ]
    )
    sampler = HunyuanVideoSampler.from_pretrained(root, args=args)
    with torch.inference_mode():
        for row in requests:
            seed = row["seed"]
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            video = sampler.predict(
                prompt=row["prompt"],
                seed=seed,
                negative_prompt=args.neg_prompt,
                **sampling,
            )["samples"][0]
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_videos_grid(video.unsqueeze(0), str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
