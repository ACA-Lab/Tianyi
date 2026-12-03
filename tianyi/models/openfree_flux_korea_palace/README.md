# FLUX Korea Palace LoRA

Apply the Korea Palace LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/flux-lora-korea-palace/tree/9b6a824f5f1b62f97ad4ade0d3a285057b0f2b6c) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_korea_palace/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_korea_palace/bench.png
```

GenEval accepted 79/80 single-object images and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.91875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_korea_palace
```
