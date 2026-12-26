"""Generate images with the mirrored FLUX.1 Dev Q4_K_S checkpoint on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.lllyasviel_flux_dev_q4_k_s import infer as reference

if __name__ == "__main__":
    run_text_workflow(
        Path(reference.__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        output_prefix="image",
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-cuda-malloc",
            "--use-pytorch-cross-attention",
        ),
    )
