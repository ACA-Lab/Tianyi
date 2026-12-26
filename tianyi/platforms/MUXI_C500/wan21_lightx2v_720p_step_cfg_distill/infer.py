"""Animate a reference image with LightX2V Wan2.1 720p on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import encode_ffv1, run_image_workflow
from tianyi.models.wan21_lightx2v_720p_step_cfg_distill import infer as reference

if __name__ == "__main__":
    run_image_workflow(
        Path(reference.__file__).parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        copy_input=True,
        configure_input=reference.set_resolution,
        seed_nodes=("10",),
        seed_field="seed",
        save_node="12",
        encode=partial(encode_ffv1, ffmpeg="/opt/tianyi/ffmpeg44/bin/ffmpeg"),
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
