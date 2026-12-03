# FLUX Lumatales LoRA

Apply the Lumatales LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 800 × 1920 pixels, 24 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/Shakker-Labs/Lumatales-FL/tree/8a07771494f995f4a39dd8afde023012195217a5) · [Sampling settings](config.json)

```sh
bash tianyi/models/shakker_lumatales/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_lumatales/bench.png
```

GenEval accepted 80/80 single-object images and 14/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.85**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_lumatales
```
