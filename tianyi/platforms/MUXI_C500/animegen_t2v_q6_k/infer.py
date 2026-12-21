"""Generate anime clips with the AnimeGen Q6_K experts on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.animegen_t2v_q6_k import infer
from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "5",
        __doc__,
        seed_nodes=("10",),
        save_node="13",
        encode=partial(encode_webp, fps=16),
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
