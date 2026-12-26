"""Generate posters with the author's Qwen prompt rewriting on MLU590."""

from diffusers.models.transformers import transformer_flux

from tianyi.models.postercraft_v1_rl.infer import main as generate
from tianyi.platforms.MLU_590.flux_rope import rotary_tables
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    generate(
        device="mlu:0",
        author_script="/opt/tianyi/postercraft/inference_offload.py",
    )


if __name__ == "__main__":
    main()
