"""Generate four-step T2V-Turbo MS clips on MetaX C500."""

import json
import os
import struct

import torch
from diffusers.utils.torch_utils import randn_tensor
from huggingface_hub import hf_hub_download, snapshot_download
from pipeline import t2v_turbo_ms_pipeline
from scheduler import t2v_turbo_scheduler

from tianyi.models.ltxv_webp import encode_rgb_h264
from tianyi.models.t2v_turbo_ms import infer
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def sample_noise(*args, **kwargs):
    # Advance the shared MACA stream once, then use A100 rounding at its old offset.
    seed, offset = struct.unpack("<QQ", torch.cuda.get_rng_state().numpy().tobytes())
    sample = randn_tensor(*args, **kwargs)
    values = normal(seed, sample.numel(), start_offset=offset).astype("float16")
    return torch.from_numpy(values).reshape_as(sample).to(sample.device)


def save_video(frames, output, fps):
    encode_rgb_h264(
        frames, frames[0].size, output, fps=fps, ffmpeg="/opt/maca/ffmpeg/bin/ffmpeg"
    )


def main():
    requests = read_requests(__doc__)
    config = json.loads((infer.MODEL / "config.json").read_text())
    base = snapshot_download(**config["base"])
    adapter = hf_hub_download(**config["lora"])
    pipe = infer.load_pipeline(base, adapter)
    # Preserve CLIP's causal mask on MACA while keeping UNet attention on SDPA.
    pipe.text_encoder.set_attn_implementation("eager")
    t2v_turbo_ms_pipeline.randn_tensor = sample_noise
    t2v_turbo_scheduler.randn_tensor = sample_noise
    infer.export_to_video = save_video
    for request in requests:
        infer.generate(pipe, request, config["sampling"], config["fps"])


if __name__ == "__main__":
    os.environ["LD_LIBRARY_PATH"] += (
        ":/opt/maca/ffmpeg/lib:/opt/maca/ffmpeg/thirdparty/lib"
    )
    main()
