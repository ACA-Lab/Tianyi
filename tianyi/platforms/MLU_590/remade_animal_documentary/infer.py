"""Generate video with Remade Animal Documentary on two MLU590 cards."""

from tianyi.models.remade_animal_documentary.infer import format_prompt
from tianyi.platforms.MLU_590.remade_wan_t2v import run

if __name__ == "__main__":
    run(
        "remade_animal_documentary",
        __doc__,
        format_prompt=format_prompt,
        use_a100_noise=True,
    )
