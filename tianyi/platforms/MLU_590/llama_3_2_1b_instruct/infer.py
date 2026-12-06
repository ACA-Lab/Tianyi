"""Score a continuation with Llama 3.2 1B Instruct on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.mmlu import configure


def main():
    configure()
    from tianyi.models.harness_likelihood import main as score

    models = Path(__file__).resolve().parents[3] / "models"
    score(models / "llama_3_2_1b_instruct/config.json", device="mlu:0")


if __name__ == "__main__":
    main()
