"""Generate moeFussion v3.0.0 images on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.moefussion_v3 import infer

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "3",
        __doc__,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        output_prefix="image",
        extra_server_args=("--database-url", "sqlite:///:memory:"),
    )
