"""Score a Llama 3.2 1B Instruct continuation with C500 eager attention."""

from pathlib import Path

from tianyi.models.harness_likelihood import main

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/llama_3_2_1b_instruct/config.json"
    )
    main(config, attn_implementation="eager")
