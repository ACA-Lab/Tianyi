# Runway Stable Diffusion v1.5 on MLU590

Stable Diffusion v1.5 turns a text prompt into a 512 × 512 image.
The first run downloads the text encoder, U-Net and VAE from the
[original model](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14).
Both platforms use the same [weights and sampling settings](../../../models/runway_stable_diffusion_v1_5/config.json).

## Inference

The CPU draws the initial noise. One MLU590 runs all three components
in FP16 with 50 PNDM steps, guidance 7.5 and an empty negative prompt.

```bash
bash tianyi/platforms/MLU_590/runway_stable_diffusion_v1_5/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images
with seeds 42–141. The MLU detector scores 80 single-object and 20
two-object prompts. The final score averages the two accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model runway_stable_diffusion_v1_5
```

Results are saved in `outputs/runway_stable_diffusion_v1_5/geneval100-mlu590/geneval_metrics.json`.
