"""Generate a video with HunyuanVideo T2V Q4_K_M."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp


def run(*, prepare_adapter=None, server_module="tianyi.models.wan_comfy_server"):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        prepare_adapter=prepare_adapter,
        server_module=server_module,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        encode=partial(encode_webp, fps=16),
    )


if __name__ == "__main__":
    run()
