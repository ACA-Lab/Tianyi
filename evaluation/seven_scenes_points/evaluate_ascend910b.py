"""Measure SLAM3R point errors on 7-Scenes Chess."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "seven_scenes_points",
        "/opt/tianyi/slam3r",
        "-c",
        "from evaluation.seven_scenes_points.score import main\n"
        "from tianyi.platforms.Ascend_910B.slam3r_i2p.infer import infer_scene\n"
        "main(predict=infer_scene)",
        "--model",
        "slam3r_i2p",
    )
