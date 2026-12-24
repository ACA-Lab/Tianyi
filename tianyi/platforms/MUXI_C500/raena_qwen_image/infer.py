"""Run the Raena Qwen-Image workflow on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from tianyi.models import comfy_video

if __name__ == "__main__":
    # The ComfyUI revision used by Raena predates the database CLI options.
    server = partial(comfy_video.comfy_server, legacy=True)
    with patch.object(comfy_video, "comfy_server", server):
        comfy_video.run_text_workflow(
            Path(__file__).parent,
            "7",
            __doc__,
            seed_nodes=("6",),
            seed_field="seed",
            save_node="12",
            output_prefix="raena",
        )
