"""Run CLEAR CogVideoX on MLU590."""

from functools import partial

from tianyi.models.clear_cogvideox import infer
from tianyi.platforms.MLU_590.precision import set_precision

remove_subtitles = partial(infer.remove_subtitles, device="mlu:0")
save_output = infer.save_output


def load_model():
    set_precision()
    return infer.load_model("mlu:0")


if __name__ == "__main__":
    set_precision()
    infer.main(device="mlu:0")
