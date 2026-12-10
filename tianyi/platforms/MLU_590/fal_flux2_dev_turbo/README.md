# fal FLUX.2-dev Turbo on MLU590

[FLUX.2-dev Turbo](https://huggingface.co/fal/FLUX.2-dev-Turbo) is an eight-step LoRA for FLUX.2-dev. The entry downloads the pinned BF16 base and adapter from ModelScope, applies adapter weight 1.0 and uses sequential CPU offload. It shares the A100 settings of 768 × 768 output, guidance 2.5, the eight published sigmas and a seeded CPU generator.

## Inference

```sh
bash tianyi/platforms/MLU_590/fal_flux2_dev_turbo/run.sh --prompt 'A photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fal_flux2_dev_turbo
```

GenEval generates one image for each of the first 100 prompts with seeds 42–141.
