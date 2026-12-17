"""Generate 720p clips with the native two-GPU HunyuanVideo FP8 sampler."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

MODEL = Path(__file__).resolve().parent
CHECKPOINT_DIR = "hunyuan-video-t2v-720p"


def generate(root, requests, config, *, device="cuda", prepare=None):
    # The author resolves checkpoint paths when hyvideo is first imported.
    os.environ["MODEL_BASE"] = str(root)
    if prepare is not None:
        prepare(root)
    from hyvideo.config import parse_args
    from hyvideo.inference import HunyuanVideoSampler
    from hyvideo.utils.file_utils import save_videos_grid

    sampling = config["sampling"]
    args = parse_args(
        argv=[
            "--model-base",
            str(root),
            "--dit-weight",
            str(root / CHECKPOINT_DIR / "transformers/mp_rank_00_model_states_fp8.pt"),
            "--model-resolution",
            "720p",
            "--video-size",
            str(sampling["height"]),
            str(sampling["width"]),
            "--video-length",
            str(sampling["video_length"]),
            "--infer-steps",
            str(sampling["infer_steps"]),
            "--cfg-scale",
            str(sampling["guidance_scale"]),
            "--flow-reverse",
            "--use-fp8",
            "--ulysses-degree",
            "2",
            "--ring-degree",
            "1",
        ]
    )
    sampler = HunyuanVideoSampler.from_pretrained(root, args=args)
    rank = torch.distributed.get_rank()
    for request in requests:
        video = sampler.predict(
            prompt=request["prompt"],
            seed=request["seed"],
            negative_prompt=sampler.args.neg_prompt,
            flow_shift=sampler.args.flow_shift,
            embedded_guidance_scale=sampler.args.embedded_cfg_scale,
            **sampling,
        )["samples"][0]
        torch.get_device_module(device).synchronize()
        if rank == 0:
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_videos_grid(video.unsqueeze(0), str(output), fps=config["fps"])
        torch.distributed.barrier()
    torch.distributed.destroy_process_group()


def main(*, device="cuda", prepare=None):
    requests = read_requests(__doc__)
    config = json.loads((MODEL / "config.json").read_text())
    base = Path(snapshot_download(**config["base"]))
    llama = Path(snapshot_download(**config["llama"]))
    clip = Path(snapshot_download(**config["clip"]))
    with TemporaryDirectory(prefix="hunyuan-video-fp8-") as directory:
        root = Path(directory)
        (root / CHECKPOINT_DIR).symlink_to(base / CHECKPOINT_DIR)
        (root / "text_encoder_2").symlink_to(clip)
        text_encoder = root / "text_encoder"
        text_encoder.mkdir()
        for folder in ("text_encoder", "tokenizer"):
            for source in (llama / folder).iterdir():
                (text_encoder / source.name).symlink_to(source)
        generate(root, requests, config, device=device, prepare=prepare)


if __name__ == "__main__":
    main()
