"""Evaluate TripoSF on the five Dora Level 1 meshes with Ascend 910B."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "dora_triposf",
        "/opt/tianyi/triposf",
        "-c",
        "from evaluation.dora_triposf.score import main; "
        "from tianyi.platforms.Ascend_910B.triposf.infer import load_model; "
        "main(model_loader=load_model)",
        "--model",
        "triposf",
    )
