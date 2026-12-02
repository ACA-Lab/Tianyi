# Shakker FLUX Dark Fantasy

Generate an image with the Dark Fantasy LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The recorded generation used 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Dark-Fantasy/tree/84d3cc06c5e0673655d593da39ed9f4be20de53c) · [Sampling parameters](config.json)

```sh
bash tianyi/models/shakker_flux_dark_fantasy/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_dark_fantasy/bench.png
```

The archived GenEval run used 100 prompts. The detector accepted 80/80 single-object and 16/20 two-object images, yielding mean category accuracy **0.9**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_dark_fantasy
```
