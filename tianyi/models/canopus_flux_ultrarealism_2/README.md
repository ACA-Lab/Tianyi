# Canopus FLUX UltraRealism 2.0

Canopus UltraRealism 2.0 is a FLUX.1-dev LoRA for photorealistic generation. The A100 runner uses the BF16 base at 1024 × 1024, 50 steps and guidance 3.5. The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face. [Canopus LoRA](https://huggingface.co/prithivMLmods/Canopus-LoRA-Flux-UltraRealism-2.0/tree/34a63fefe46adf114a0f18d811d75b9241da6b10) · [Sampling settings](config.json)

## Inference

```sh
bash tianyi/models/canopus_flux_ultrarealism_2/run.sh \
    --prompt 'a photo of a park bench after the rain' --seed 42 --output /outputs/bench.png
```

## Evaluation

The evaluation uses the first 100 GenEval prompts with CPU seeds 42–141. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model canopus_flux_ultrarealism_2
```
