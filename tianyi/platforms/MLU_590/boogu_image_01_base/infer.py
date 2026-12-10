"""Generate images with Boogu Image 0.1 Base on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.boogu_image import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/boogu_image_01_base/config.json"


def swiglu(gate, value):
    # The native FlashAttention kernel rounds once, after multiplying both inputs.
    gate_fp32 = gate.float()
    output = (gate_fp32 * value.float()) / (1 + torch.exp(-gate_fp32))
    return output.to(gate.dtype)


def rope_forward_on_cpu(forward):
    def wrapped(
        self,
        freqs_cis,
        attention_mask,
        l_effective_ref_img_len,
        l_effective_img_len,
        ref_img_sizes,
        img_sizes,
        device,
    ):
        return forward(
            self,
            [table.cpu() for table in freqs_cis],
            attention_mask.cpu(),
            l_effective_ref_img_len,
            l_effective_img_len,
            ref_img_sizes,
            img_sizes,
            "cpu",
        )

    return wrapped


def install_operators():
    from boogu.models import attention_processor, embeddings
    from boogu.models.transformers import block_lumina2, rope
    from boogu.pipelines.boogu import pipeline_boogu

    block_lumina2.swiglu = swiglu
    for embedder in (
        rope.BooguImageRotaryPosEmbed,
        rope.BooguImageDoubleStreamRotaryPosEmbed,
    ):
        embedder.forward = rope_forward_on_cpu(embedder.forward)

    apply_rotary = embeddings.apply_rotary_emb

    def rotate(states, frequencies, use_real=True, use_real_unbind_dim=-1):
        if use_real:
            return apply_rotary(states, frequencies, use_real, use_real_unbind_dim)
        rotated = apply_rotary(
            states.cpu(), frequencies.cpu(), False, use_real_unbind_dim
        )
        return rotated.to(states.device)

    embeddings.apply_rotary_emb = attention_processor.apply_rotary_emb = rotate
    return pipeline_boogu.BooguImagePipeline


def load_pipeline(config):
    prepare_runtime()
    pipeline_class = install_operators()
    from tianyi.models.boogu_image import load_pipeline as load_checkpoint

    return load_checkpoint(
        config, pipeline_class=pipeline_class, prompt_list=False, device="mlu:0"
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
