"""Generate images with Qwen-Image-2512 Lightning 4-step on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.qwen_image.infer import apply_rotary


def prepare_pipeline(pipe):
    from diffusers.models.transformers import transformer_qwenimage as qwen

    embedder = pipe.transformer.pos_embed
    original_forward = embedder.forward
    original_rotary = qwen.apply_rotary_emb_qwen

    def rotary_tables(video_fhw, txt_seq_lens=None, device=None, max_txt_seq_len=None):
        tables = original_forward(
            video_fhw,
            txt_seq_lens=txt_seq_lens,
            device=torch.device("cpu"),
            max_txt_seq_len=max_txt_seq_len,
        )
        if torch.device(device or "cpu").type != "mlu":
            return tables
        return tuple(
            torch.view_as_real(table).contiguous().to(device) for table in tables
        )

    def rotate(states, frequencies, use_real=True, use_real_unbind_dim=-1):
        if states.device.type == "mlu" and not use_real:
            return apply_rotary(states, frequencies)
        return original_rotary(states, frequencies, use_real, use_real_unbind_dim)

    embedder.forward = rotary_tables
    qwen.apply_rotary_emb_qwen = rotate

    # Keep the sequential offload hooks' CPU weights in RAM.
    with torch.no_grad():
        for model in (pipe.text_encoder, pipe.transformer, pipe.vae):
            for parameter in model.parameters():
                parameter.data = parameter.detach().clone()


if __name__ == "__main__":
    sys.modules.setdefault("transformer_engine", None)

    from tianyi.models.qwen_image_2512_lightning_4step.infer import load_pipeline

    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_image_2512_lightning_4step/config.json"
    )
    run_cli(
        partial(load_pipeline, device="mlu:0", prepare=prepare_pipeline),
        config,
        __doc__,
    )
