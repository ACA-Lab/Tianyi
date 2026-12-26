"""Generate videos with Calcuis HunyuanVideo GGUF on MetaX C500."""

from functools import partial
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.calcuis_hunyuan_video_gguf import infer
from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp_h264

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "44",
        __doc__,
        seed_nodes=("25",),
        save_node="75",
        encode=partial(
            encode_webp_h264, fps=24, crf=10, threads=16, ffmpeg=get_ffmpeg_exe()
        ),
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
