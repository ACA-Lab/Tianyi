# FLUX Korea Palace LoRA

The [Korea Palace LoRA](https://huggingface.co/openfree/flux-lora-korea-palace/tree/9b6a824f5f1b62f97ad4ade0d3a285057b0f2b6c) adapts FLUX.1-dev for Korean palace imagery. The [shared settings](config.json) use the BF16 base model at 1024 × 1024, 50 steps and guidance 3.5 with a CPU generator.

## Inference

```sh
bash tianyi/models/openfree_flux_korea_palace/run.sh --prompt 'a Korean palace in winter' --seed 42 --output /outputs/palace.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_korea_palace
```

The benchmark scores the first 100 GenEval prompts. [GenEval protocol](../../../evaluation/geneval/README.md)
