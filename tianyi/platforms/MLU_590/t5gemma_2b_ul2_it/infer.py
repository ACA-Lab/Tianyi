"""Score a continuation with T5Gemma 2B-2B UL2 IT on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.mmlu import configure


def main():
    configure()
    from tianyi.models.harness_likelihood import main as score

    config = (
        Path(__file__).resolve().parents[3] / "models/t5gemma_2b_ul2_it/config.json"
    )
    score(config, device="mlu:0")


if __name__ == "__main__":
    main()
