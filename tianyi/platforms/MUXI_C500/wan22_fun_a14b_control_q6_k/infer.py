"""Generate a video from a driving clip and a reference image on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.wan22_fun_a14b_control_q6_k import infer as reference

if __name__ == "__main__":
    run_image_to_video(
        Path(reference.__file__).parent,
        __doc__,
        copy_input=True,
        image_node="7",
        control_node="15",
        prompt_node="5",
        seed_nodes=("10",),
        save_node="14",
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
