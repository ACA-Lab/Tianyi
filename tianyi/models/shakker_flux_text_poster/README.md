# Shakker FLUX Text Poster

[Text Poster](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Text-Poster/tree/0be8bb508a393379cc3be31108b4767a925425d3) is a FLUX.1-dev LoRA that creates illustrated posters with large lettering. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

## Inference

Run from the repository root. The launcher adds `Text poster,` to each prompt. The adapter uses its default strength of 1.0.

```sh
bash tianyi/models/shakker_flux_text_poster/run.sh \
    --prompt 'a red bicycle at the seaside' --seed 42 --output /outputs/text_poster.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141. Both platforms use the [same settings](config.json) for FP16 inference at 1024 × 1024 with 28 FlowMatch Euler steps and guidance 3.5.

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_text_poster
```
