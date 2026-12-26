# Timeless Diffusion on MLU590

[Timeless Diffusion](https://huggingface.co/wavymulder/timeless-diffusion/tree/d0854bb394085c8dec3504a8f85bf69d2e370f40)
is a photographic fine-tune of Stable Diffusion 1.5.
The author suggests starting the prompt with `timeless style`.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/timeless_diffusion/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/timeless_diffusion/run.sh \
    --prompt 'timeless style, a wooden fishing boat on a still lake, morning mist' \
    --seed 42 --output /outputs/boat.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model timeless_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
