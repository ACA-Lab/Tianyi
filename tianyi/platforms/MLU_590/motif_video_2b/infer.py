"""Generate a Motif-Video 2B clip on MLU590."""

import json
import sys
from functools import wraps
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.video_diffusion import read_requests, write_video
from tianyi.platforms.MLU_590.precision import set_precision


def native_attention(dispatch):
    @wraps(dispatch)
    def attend(query, key, value, *args, **kwargs):
        if query.device.type != "mlu" or max(query.shape[1], key.shape[1]) < 114080:
            return dispatch(query, key, value, *args, **kwargs)

        # Diffusers passes BLHD. CNNL fused SDPA needs contiguous BHLD storage.
        query, key, value = (
            tensor.transpose(1, 2).contiguous().transpose(1, 2)
            for tensor in (query, key, value)
        )
        with torch.backends.mlu.sdp_kernel(
            enable_flash=True,
            enable_math=False,
            enable_mem_efficient=True,
            enable_cudnn=False,
        ):
            return dispatch(query, key, value, *args, **kwargs)

    return attend


def main():
    requests = read_requests(__doc__)
    # This pipeline uses native SDPA and does not load CUDA extensions.
    sys.modules.update(
        dict.fromkeys(
            (
                "bitsandbytes",
                "deepspeed",
                "flash_attn",
                "transformer_engine",
                "xformers",
            )
        )
    )

    from diffusers.models.transformers import transformer_motif_video as motif

    from tianyi.models.motif_video import load_pipeline

    motif.dispatch_attention_fn = native_attention(motif.dispatch_attention_fn)
    torch.set_num_threads(8)
    set_precision()
    device = "mlu:0"
    config_path = (
        Path(__file__).resolve().parents[3] / "models/motif_video_2b/config.json"
    )
    config = json.loads(config_path.read_text())
    pipe = load_pipeline(config).to(device)
    with torch.inference_mode():
        for request in requests:
            generator = torch.Generator(device=device).manual_seed(request["seed"])
            frames = pipe(
                prompt=request["prompt"], generator=generator, **config["sampling"]
            ).frames[0]
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            write_video(frames, output, config["fps"])


if __name__ == "__main__":
    main()
