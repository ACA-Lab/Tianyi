# Shakker FLUX Dark Fantasy

Generate an image with the Dark Fantasy LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The adapter runs at the recommended scale of 0.8 with 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Dark-Fantasy/tree/84d3cc06c5e0673655d593da39ed9f4be20de53c) · [Sampling parameters](config.json)

```sh
bash tianyi/models/shakker_flux_dark_fantasy/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_dark_fantasy/bench.png
```

Evaluate the first 100 GenEval prompts using seeds 42 to 141. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_dark_fantasy
```
