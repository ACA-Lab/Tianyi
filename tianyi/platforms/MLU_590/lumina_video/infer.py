"""Generate clips with the Lumina-Video f24R960 checkpoint on two MLU590s."""

import argparse
import json
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.video_diffusion import read_requests

CONFIG = Path(__file__).resolve().parents[3] / "models/lumina_video/config.json"


def main():
    requests = read_requests(__doc__)
    # The qualified run used PyTorch RMSNorm and native FlashAttention.
    for package in ("apex", "deepspeed", "xformers", "transformer_engine"):
        sys.modules[package] = None
    warnings.filterwarnings("error", message=r".*fall back to run on the CPU.*")

    import torch
    import torch.distributed as dist
    from huggingface_hub import snapshot_download

    from tianyi.platforms.MLU_590.precision import set_precision

    if torch.mlu.device_count() != 2:
        raise RuntimeError("Lumina-Video requires two visible MLU devices")
    torch.mlu.set_device(0)
    set_precision()
    torch.set_num_threads(8)

    from generate import CANDIDATE_SAMPLE_CONFIGS, VideoSampler, set_sequence_parallel

    config = json.loads(CONFIG.read_text())
    checkpoint = snapshot_download(
        "Alpha-VLLM/Lumina-Video-f24R960",
        revision=config["revision"],
        allow_patterns=["model_args.pth", "consolidated.00-of-01.pth"],
    )
    with TemporaryDirectory(prefix="lumina-video-") as temp:
        rendezvous = (Path(temp) / "cncl").as_uri()
        dist.init_process_group("cncl", init_method=rendezvous, rank=0, world_size=1)
        try:
            set_sequence_parallel(1)
            sampler = VideoSampler(
                argparse.Namespace(ckpt=checkpoint, precision="bf16", hf_token=None),
                gemma_revision=config["gemma_revision"],
                vae_revision=config["vae_revision"],
            )
            sampler.vae.enable_tiling(
                tile_sample_min_height=256,
                tile_sample_min_width=256,
                tile_overlap_factor_height=0.25,
                tile_overlap_factor_width=0.25,
            )
            sampler.vae.enable_slicing()
            for row in requests:
                output = Path(row["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=output.parent) as work:
                    sampler.sample_one_config(
                        "1248x704",
                        24,
                        96,
                        row["prompt"],
                        "",
                        CANDIDATE_SAMPLE_CONFIGS["f24F96R960"],
                        work,
                        seed=row["seed"],
                    )
                    next(Path(work).glob("*.mp4")).replace(output)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
