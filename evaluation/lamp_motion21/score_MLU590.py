"""Apply the Motion21 segment checks to the MLU planner's tags."""

from pathlib import Path

from tianyi.platforms.MLU_590.lamp_qwen25_vl.infer import generate, load_model

if __name__ == "__main__":
    model = load_model()
    from evaluation.lamp_motion21.evaluate import evaluate

    evaluate(Path("/outputs"), model, generate)
