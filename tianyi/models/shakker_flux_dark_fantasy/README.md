# Shakker FLUX Dark Fantasy

[Dark Fantasy](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Dark-Fantasy/tree/84d3cc06c5e0673655d593da39ed9f4be20de53c) is a FLUX.1-dev LoRA that gives fantasy characters metallic costumes and dramatic lighting. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

## Inference

Run from the repository root. The adapter runs at strength 0.8. No trigger word is needed.

```sh
bash tianyi/models/shakker_flux_dark_fantasy/run.sh \
    --prompt 'a knight under a crescent moon in a ruined city' --seed 42 --output /outputs/dark_fantasy.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141. Both platforms use the [same settings](config.json) for FP16 inference at 1024 × 1024 with 28 FlowMatch Euler steps and guidance 3.5.

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_dark_fantasy
```
