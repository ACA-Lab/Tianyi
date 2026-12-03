"""Generate a video with Remade Animal Documentary."""

from pathlib import Path

from tianyi.models.remade_wan_t2v import run_adapter


def format_prompt(prompt):
    return "4n1m4l animal documentary, " + prompt.rstrip(" .") + "."


if __name__ == "__main__":
    run_adapter(Path(__file__).resolve().parent, __doc__, format_prompt=format_prompt)
