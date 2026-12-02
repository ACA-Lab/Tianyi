# FLUX Ton618 Only Stickers LoRA

Apply the Ton618 Only Stickers LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/prithivMLmods/Ton618-Only-Stickers-Flux-LoRA/tree/e807d7f5734cfbdd019f659b8e2a86e1af7fd81c) · [Sampling settings](config.json)

```sh
bash tianyi/models/prithiv_flux_ton618_stickers/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/prithiv_flux_ton618_stickers/bench.png
```

GenEval accepted 79/80 single-object images and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.94375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model prithiv_flux_ton618_stickers
```
