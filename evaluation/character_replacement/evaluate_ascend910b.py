"""Score paired character replacements on Ascend 910B."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        benchmark="character_replacement",
        ascend=True,
        judge_451=("qwen_monochrome_charachange",),
    )
