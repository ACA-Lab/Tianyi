"""Generate video with Wan2.1 T2V FusionX Q6_K on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp
from tianyi.models.wan21_t2v_fusionx_q6_k import infer

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "5",
        __doc__,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp, fps=16),
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
