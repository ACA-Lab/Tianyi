"""Animate an image to the reference beat with the fal LTX-2.3 v2 LoRA."""

from pathlib import Path

from tianyi.platforms.MLU_590.comfy_ltx import run


def audio_prompt(scene):
    scene = scene.strip()
    if not scene.endswith((".", "!", "?")):
        scene += "."
    return (
        f"sound-driven video, audio-reactive motion, continuous visual flow. {scene} "
        "The same subject and scene move visibly to the reference audio beat."
    )


if __name__ == "__main__":
    run(Path(__file__).parent, __doc__, image_node="30", format_prompt=audio_prompt)
