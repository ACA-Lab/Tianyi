"""Generate short anime clips with VDO Animov 512x on Ascend 910B."""

from pathlib import Path

import torch

from tianyi.models.vdo_animov_512x.infer import load_pipeline
from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def initial_latents(row, sampling):
    shape = (
        1,
        4,
        sampling["num_frames"],
        sampling["height"] // 8,
        sampling["width"] // 8,
    )
    latents = sfu_noise(
        shape,
        generator=torch.Generator().manual_seed(row["seed"]),
        device="cpu",
        dtype=torch.float16,
    )
    return {"latents": latents}


if __name__ == "__main__":
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    torch.set_num_threads(4)
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/vdo_animov_512x/config.json",
        save_video=write_rounded_video,
        request_inputs=initial_latents,
        generator_device="cpu",
        device="npu:0",
    )
