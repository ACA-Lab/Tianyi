"""Measure point cloud distance against valid Kinect depths on 7-Scenes Chess on Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "seven_scenes_valid_depth",
        ["align3r_depthpro"],
        "seven-scenes-valid-depth",
        python_paths={
            "align3r_depthpro": "/opt/tianyi/align3r:/opt/tianyi/align3r/third_party/ml-depth-pro/src:/opt/tianyi/align3r/deps:/opt/tianyi/da3"
        },
    )
