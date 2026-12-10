"""Generate images with Boogu Image 0.1 Turbo on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.boogu_image import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/boogu_image_01_turbo/config.json"


def install_rotary():
    from boogu.models import attention_processor, embeddings
    from boogu.models.transformers import rope

    build_table = rope.get_1d_rotary_pos_embed
    apply_rotary = embeddings.apply_rotary_emb

    def pack_table(*args, **kwargs):
        return torch.view_as_real(build_table(*args, **kwargs)).float().flatten(-2)

    def rotate(states, frequencies, use_real=True, use_real_unbind_dim=-1):
        if use_real:
            return apply_rotary(states, frequencies, use_real, use_real_unbind_dim)
        real, imag = states.float().unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = frequencies.unflatten(-1, (-1, 2)).unsqueeze(2).unbind(-1)
        return (
            torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
            .flatten(-2)
            .to(states.dtype)
        )

    rope.get_1d_rotary_pos_embed = pack_table
    embeddings.apply_rotary_emb = attention_processor.apply_rotary_emb = rotate


def load_pipeline(config):
    prepare_runtime()
    install_rotary()

    from boogu.pipelines.boogu.pipeline_boogu_turbo import BooguImageTurboPipeline

    from tianyi.models.boogu_image import load_pipeline as load_checkpoint

    return load_checkpoint(
        config, pipeline_class=BooguImageTurboPipeline, prompt_list=True, device="mlu:0"
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
