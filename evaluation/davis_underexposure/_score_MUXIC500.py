"""Run the DAVIS scorer with the C500 ComfyUI settings."""

from functools import partial

from evaluation.davis_underexposure import score
from tianyi.platforms.MUXI_C500.ltx23_black_magic.infer import SERVER_ARGS

if __name__ == "__main__":
    score.edit_videos = partial(score.edit_videos, server_args=SERVER_ARGS)
    score.main()
