"""Generate flat-color animation with the Wan2.1 adapter."""

from pathlib import Path

from tianyi.models.remade_wan_t2v import run_adapter


def format_prompt(prompt):
    return "flat color, no lineart " + prompt


if __name__ == "__main__":
    run_adapter(Path(__file__).resolve().parent, __doc__, format_prompt=format_prompt)
