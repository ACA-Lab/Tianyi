"""Generate videos with Calcuis LTXV 0.9.6 Dev F16 on MetaX C500."""

from pathlib import Path

from tianyi.models.calcuis_ltxv_096_dev_f16 import infer
from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        seed_field="noise_seed",
        save_node="9",
        encode=infer.encode_pngs,
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "calcuis-gguf",
        ),
    )
