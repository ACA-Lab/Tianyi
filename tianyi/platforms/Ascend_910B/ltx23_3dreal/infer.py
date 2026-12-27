from tianyi.models.ltx23_3dreal.infer import parse_requests
from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main(
        "ltx23_3dreal",
        requests=parse_requests(),
        video_node="24",
        video_key="video_path",
        native_noise=True,
    )
