# Picasso Diffusion 1.1 on MLU590

[Picasso Diffusion 1.1](https://huggingface.co/aipicasso/picasso-diffusion-1-1) is a Stable Diffusion checkpoint for text-to-image generation. It uses the [A100 negative prompt](../../../models/picasso_diffusion_1_1/config.json), PNDM with 20 steps and guidance 7.5.

## Inference

Prepare the [shared A100 noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the checkpoint from Hugging Face and loads it in FP16. Each prompt produces a 512 × 512 image on one MLU590.

```sh
bash tianyi/platforms/MLU_590/picasso_diffusion_1_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The CPU scorer averages single-object and two-object accuracy. The scores were **0.24375** on MLU590 and **0.2375** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model picasso_diffusion_1_1
```
