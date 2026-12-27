"""Relight a 33-frame clip using the direction of the light on the ball."""

from tianyi.models.ltx_video_edit import parse_request
from tianyi.platforms.Ascend_910B.comfy_ltx import main


def relight(requests):
    main(
        "ltx23_relight",
        requests=requests,
        video_node="8",
        seed_nodes=("16",),
        save_node="26",
    )


if __name__ == "__main__":
    relight([parse_request(__doc__)])
