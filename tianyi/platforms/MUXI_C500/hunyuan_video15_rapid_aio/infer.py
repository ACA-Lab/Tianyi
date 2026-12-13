"""Generate HunyuanVideo 1.5 Rapid AIO clips on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.hunyuan_video15_rapid_aio import infer

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "3",
        __doc__,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        encode=infer.encode_video,
        extra_server_args=("--disable-cuda-malloc", "--disable-all-custom-nodes"),
    )
