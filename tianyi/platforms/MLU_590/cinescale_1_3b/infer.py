"""Run CineScale with BF16 LoRA merging and complex128 rotary embeddings."""

from transformers.integrations import deepspeed

from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_rotary import phase_rotation


def main():
    set_precision()
    # The bundled UMT5 encoder does not use DeepSpeed or its CUDA kernels.
    deepspeed.is_deepspeed_available = lambda: False
    from diffsynth.models import wan_video_dit

    from tianyi.models.cinescale_1_3b.infer import main as generate

    rotate = phase_rotation()

    def rope_apply(x, freqs, num_heads):
        return rotate(x.unflatten(-1, (num_heads, -1)), freqs).flatten(2)

    wan_video_dit.rope_apply = rope_apply
    generate(device="mlu:0")


if __name__ == "__main__":
    main()
