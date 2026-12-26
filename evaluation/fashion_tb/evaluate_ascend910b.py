"""Score virtual try-on with the Fashion-TB composite protocol on Ascend 910B."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        benchmark="fashion_tb",
        settings="fashion_tb.json",
        ascend=True,
        judge_451={"qwen_tryon_alpha"},
    )
