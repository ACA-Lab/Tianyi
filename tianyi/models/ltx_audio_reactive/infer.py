"""Generate audio-reactive LTX 2.3 videos with the frozen ComfyUI graph."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video


def audio_prompt(scene):
    scene = scene.strip()
    if not scene.endswith((".", "!", "?")):
        scene += "."
    return (
        f"A continuous audio-reactive video, audio-reactive. Phase 1: {scene} "
        "Phase 2: the same subject and scene pulse visibly with the reference audio beat. "
        "Phase 3: the motion develops in rhythm while preserving that subject and scene. "
        "Phase 4: the motion resolves in synchrony with the music."
    )


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="30",
        prompt_node="5",
        format_prompt=audio_prompt,
    )
