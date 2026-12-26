"""Generate a video with Krea Realtime Video on MetaX C500."""

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F


def context_length(
    device, num_frames, frame_seqlen, num_frame_per_block, local_attn_size
):
    if num_frames != num_frame_per_block or local_attn_size != -1:
        raise ValueError("Krea context attention requires one complete block")
    return num_frames * frame_seqlen


def context_attention(query, key, value, block_mask, kernel_options):
    # The context block attends densely. Each padding token attends only to itself.
    end = block_mask
    context = F.scaled_dot_product_attention(
        query[:, :, :end], key[:, :, :end], value[:, :, :end]
    )
    return torch.cat((context, value[:, :, end:]), dim=2)


def main():
    os.environ["DISABLE_SAGEATTENTION"] = "1"
    from diffusers.utils import import_utils

    import_utils._flash_attn_available = False
    from transformer import attention, causal_model, model

    from tianyi.models.krea_realtime_video import infer

    requests = infer.read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipe = infer.load_model(config)
    for module in (attention, model):
        module.FLASH_ATTN_2_AVAILABLE = False
        module.FLASH_ATTN_3_AVAILABLE = False
    causal_model.get_block_mask = context_length
    causal_model.flex_attention = context_attention

    for row in requests:
        frames = infer.generate(pipe, row["prompt"], row["seed"], config)
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        infer.export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
