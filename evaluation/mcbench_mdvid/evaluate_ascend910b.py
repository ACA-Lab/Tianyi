"""Measure motion deviation on the fifteen MC-Bench clips."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "mcbench-mdvid-ascend910b",
        "/opt/tianyi/motionpro:/opt/tianyi/motionpro/deps:/opt/tianyi/motionpro/tools/co-tracker:"
        "/opt/tianyi/hi3d/deps:/opt/sd15:/opt/vbench",
        "-c",
        "from tianyi.platforms.Ascend_910B.motionpro.infer import run; run(evaluate=True)",
    )
