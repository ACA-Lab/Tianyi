"""Score MotionCrafter on eight Sintel frames on Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "sintel_motioncrafter",
        ["motioncrafter"],
        "sintel",
        python_paths={
            "motioncrafter": "/opt/tianyi/motioncrafter:/opt/comfy-qwen:/opt/sd1:/opt/sd15:/opt/flux"
        },
    )
