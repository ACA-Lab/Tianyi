"""Generate video with the Bernini-R Q4_K_M experts on MetaX C500."""

from pathlib import Path

from tianyi.models.bernini_r_gguf_q4_k_m import infer
from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "5",
        __doc__,
        seed_nodes=("11",),
        save_node="16",
        output_key="berninir_video",
        extra_server_args=("--disable-dynamic-vram", "--disable-triton-backend"),
    )
