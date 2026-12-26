"""Generate video from a reference image with MAGREF on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.magref_wan21_i2v_q6_k import infer

if __name__ == "__main__":
    run_image_to_video(
        Path(infer.__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="16",
        prepare_image=infer.pack_reference,
        server_args=(),
    )
