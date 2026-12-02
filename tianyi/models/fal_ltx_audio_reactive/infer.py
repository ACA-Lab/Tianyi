"""Generate an audio-reactive clip with the fal LTX 2.3 v2 LoRA."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video


def audio_prompt(scene):
    scene = scene.strip()
    if not scene.endswith((".", "!", "?")):
        scene += "."
    return (
        f"sound-driven video, audio-reactive motion, continuous visual flow. {scene} "
        "The same subject and scene move visibly to the reference audio beat."
    )


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="30",
        prompt_node="5",
        format_prompt=audio_prompt,
    )
