"""Generate and score the 15 DAVIS pose windows on Ascend 910B."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    model = "ltx097_pose_control"
    paths = (
        "/opt/tianyi/ltx097-controls/deps:/opt/ComfyUI:/opt/tianyi/comfy-ltx098/deps"
        ":/opt/sd1:/opt/kleinkv:/opt/comfy-qwen:/opt/comfy"
        ":/opt/tianyi/davis-pose:/opt/sd15:/opt/wan:/opt/vbench:/opt/pixart"
    )
    evaluate("davis_pose", [model], "davis-pose", python_paths={model: paths})
