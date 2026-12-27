"""Evaluate CraftsMan on Google Scanned Objects using Ascend 910B."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "gso_craftsman",
        "/opt/tianyi/craftsman:/opt/tianyi/motionstreamer/deps:/opt/sd1:/opt/comfy-qwen:/opt/sd15:/opt/tianyi/wam",
        "-c",
        "from evaluation.gso_craftsman.evaluate import main; "
        "from tianyi.platforms.Ascend_910B.craftsman.infer import load_pipeline; "
        "main(loader=load_pipeline)",
    )
