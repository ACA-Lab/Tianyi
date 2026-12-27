"""Measure LucidFusion relative pose accuracy on GSO-10."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "lucidfusion_gso_pose",
        "/opt/tianyi/lucidfusion:/opt/sd1:/opt/comfy-qwen",
        "--bash",
        "-ec",
        """
        python -m evaluation.lucidfusion_gso_pose.prepare
        python -m tianyi.platforms.Ascend_910B.lucidfusion.infer --requests /outputs/requests.jsonl
        python -m evaluation.lucidfusion_gso_pose.score "$@"
        """,
        "bash",
    )
