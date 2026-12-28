"""Evaluate LDM3D-SR on fifteen ETH3D views."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "eth3d_rgbd_super_resolution",
        "/opt/tianyi/ldm3d-sr:/opt/sd1:/opt/sd15",
        "-c",
        "from evaluation.eth3d_rgbd_super_resolution.score import main\n"
        "from tianyi.platforms.Ascend_910B.ldm3d_sr.infer import run\n"
        "run(main)",
        "--model",
        "ldm3d_sr",
    )
