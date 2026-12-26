# CADBench

This evaluation downloads the published CADBench dataset and uses the first five Simulative and first five Wild instructions in file order. Both platforms use seeds 42 through 51. [CADBench dataset](https://huggingface.co/datasets/FreedomIntelligence/CADBench/tree/62ab9da214eb305d41229a69c91df75b9d4f543e)

Run from the repository root after setting up the model's platform environment.

| Platform | Command |
| --- | --- |
| [A100](../../tianyi/models/blenderllm/README.md) | `python3 evaluation/cadbench/evaluate.py` |
| [MetaX C500](../../tianyi/platforms/MUXI_C500/blenderllm/README.md) | `python3 evaluation/cadbench/evaluate_MUXIC500.py` |

The evaluator extracts Python from each response and runs it for up to 45 seconds in an isolated Blender 4.0.2 container. The metric is the fraction of scripts that execute successfully. Raw responses, Blender logs and per-case results are saved under `outputs/blenderllm/cadbench`. Use `--output-dir` to select another directory.

Both platforms executed 9 of the 10 scripts successfully.
