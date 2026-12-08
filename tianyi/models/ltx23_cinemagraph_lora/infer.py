"""Animate a reference image with LTX-2.3 Cinemagraph LoRA."""

import shutil
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def copy_silent_video(files, output):
    audio_video = files[0]
    # VideoHelperSuite also writes the silent H.264 stream selected by the evaluator.
    silent = audio_video.with_name(audio_video.name.removesuffix("-audio.mp4") + ".mp4")
    shutil.copyfile(silent, output)


def main(prepare_server=None, *, load_workflow=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="167",
        prompt_node="352",
        prompt_key="value",
        seed_nodes=("115", "114"),
        copy_input=True,
        save_node="140",
        output_key="gifs",
        encode=copy_silent_video,
        prepare_adapter=prepare_server,
        load_workflow=load_workflow,
    )


if __name__ == "__main__":
    main()
