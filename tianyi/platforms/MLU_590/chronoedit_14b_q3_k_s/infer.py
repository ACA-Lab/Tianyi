"""Generate a five-frame ChronoEdit transition on MLU590."""

from functools import partial

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.chronoedit_14b_q3_k_s.infer import encode_clip
from tianyi.platforms.MLU_590.wan_gguf import run_i2v

if __name__ == "__main__":
    run_i2v(
        "chronoedit_14b_q3_k_s",
        __doc__,
        image_node="7",
        prompt_node="9",
        seed_nodes=("12",),
        seed_field="seed",
        save_node="14",
        copy_input=True,
        encode=partial(encode_clip, ffmpeg=get_ffmpeg_exe()),
    )
