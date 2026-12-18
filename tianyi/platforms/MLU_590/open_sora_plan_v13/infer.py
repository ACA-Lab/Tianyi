"""Generate a 33-frame video with Open-Sora Plan v1.3 on MLU590."""

import json
from argparse import Namespace
from pathlib import Path

import imageio.v2 as imageio
import torch
from huggingface_hub import snapshot_download
from opensora.utils.sample_utils import prepare_pipeline
from opensora.utils.utils import set_seed

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    encoder = snapshot_download(**config["text_encoder"])
    set_precision()
    torch.mlu.set_device(0)
    args = Namespace(
        model_path=str(checkpoint / "any93x640x640"),
        ae="WFVAEModel_D8_4x8x8",
        ae_path=str(checkpoint / "vae"),
        text_encoder_name_1=encoder,
        text_encoder_name_2=None,
        cache_dir=None,
        version="v1_3",
        model_type="t2v",
        enable_tiling=False,
        save_memory=False,
        compile=False,
        sp=False,
        **config["scheduler"],
    )
    pipeline = prepare_pipeline(args, torch.float16, torch.device("mlu:0"))
    for row in requests:
        set_seed(row["seed"], rank=0, device_specific=True)
        video = pipeline(row["prompt"], **config["sampling"]).videos[0]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(str(output), video, fps=config["fps"], quality=6)


if __name__ == "__main__":
    main()
