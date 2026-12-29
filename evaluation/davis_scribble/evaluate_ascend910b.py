"""Score 15 SparseCtrl animations against the corresponding DAVIS frames."""

from evaluation.ascend910b import evaluate_directory

if __name__ == "__main__":
    evaluate_directory(
        "davis_scribble",
        "/opt/tianyi/sparsectrl:/opt/sdxl030",
        "-c",
        "from evaluation.davis_scribble.score import main; "
        "from tianyi.platforms.Ascend_910B.animatediff_sparsectrl_scribble.infer import run; run(main)",
        "--model",
        "animatediff_sparsectrl_scribble",
        "--ffmpeg",
        "/opt/ffmpeg44/bin/ffmpeg",
    )
