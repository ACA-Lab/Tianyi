import numpy as np

from tianyi.models.ltx2_pose_control.infer import guide_batch, parse_request
from tianyi.platforms.Ascend_910B.comfy_ltx import main


def write_poses(directory, graph, request):
    canvas = graph["8"]["inputs"]
    guides = guide_batch(
        request["guide_dir"], canvas["length"], (canvas["width"], canvas["height"])
    )
    np.save(directory / graph["24"]["inputs"]["file"], guides)


if __name__ == "__main__":
    main(
        "ltx2_pose_control",
        requests=[vars(parse_request())],
        prepare_input=write_poses,
        native_noise=True,
    )
