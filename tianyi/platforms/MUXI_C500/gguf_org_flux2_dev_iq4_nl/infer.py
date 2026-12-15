"""Generate a FLUX.2-dev image with IQ4_NL weights on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.gguf_org_flux2_dev_iq4_nl import infer as reference

if __name__ == "__main__":
    run_text_workflow(
        Path(reference.__file__).parent,
        "6",
        __doc__,
        seed_nodes=("25",),
        seed_field="noise_seed",
        save_node="9",
        output_prefix="image",
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
