"""Generate a Calcuis Wan2.1 T2V 14B Q4_K_M video on MetaX C500."""

from pathlib import Path

from tianyi.models.calcuis_wan21_t2v_q4_k_m import infer
from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "4",
        __doc__,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="11",
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "wan_vae",
        ),
    )
