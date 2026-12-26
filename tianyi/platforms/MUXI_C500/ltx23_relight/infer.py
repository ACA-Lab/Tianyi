"""Relight video using the direction shown by a light-reference ball on C500."""

from pathlib import Path

from tianyi.models.ltx23_relight import infer as reference
from tianyi.models.ltx_video_edit import run_cli

SERVER_ARGS = (
    "--disable-dynamic-vram",
    "--disable-cuda-malloc",
    "--disable-smart-memory",
    "--async-offload",
    "1",
    "--reserve-vram",
    "12",
    "--cpu-vae",
    "--disable-all-custom-nodes",
    "--whitelist-custom-nodes",
    "LTXVideoDecode",
)

if __name__ == "__main__":
    run_cli(
        Path(reference.__file__).parent,
        __doc__,
        server_args=SERVER_ARGS,
    )
