"""Answer the full COCO spatial VQA set on a single card."""

from pathlib import Path

from evaluation.coco_spatial_vqa.score import answer_rows, load_questions, write_results
from tianyi.platforms.MLU_590.qwen25_vl_7b_awq import infer

if __name__ == "__main__":
    answers = answer_rows(
        infer, infer.checkpoint(), enumerate(load_questions()), "mlu:0"
    )
    write_results(Path("/outputs"), answers)
