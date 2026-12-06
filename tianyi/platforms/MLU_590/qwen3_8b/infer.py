"""Score a continuation with Qwen3-8B on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.mmlu import configure


def main():
    configure()
    from tianyi.models.harness_likelihood import main as score

    config = Path(__file__).resolve().parents[3] / "models/qwen3_8b/config.json"
    score(config, device="mlu:0")


if __name__ == "__main__":
    main()
