# Valorant Diffusion on MLU590

[Valorant Diffusion](https://huggingface.co/ItsJayQz/Valorant_Diffusion/tree/0e3bc58736c7c0a54d080b5c20f22bf90b9c3d5f)
is a Stable Diffusion model fine-tuned on game illustrations. The author
recommends adding `valorant style` to the prompt for that look.

## Inference

The first run downloads the [same components as A100](../../../models/valorant_diffusion/config.json)
from Hugging Face. The CPU draws the initial noise. One MLU590 generates
a 512 × 512 image in FP16 with 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/valorant_diffusion/run.sh \
  --prompt 'a lighthouse at dusk, valorant style' --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts without the style phrase, with seeds 42–141. The score averages
the accuracies for 80 single-object and 20 two-object prompts.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model valorant_diffusion
```

Results are saved in `outputs/valorant_diffusion/geneval100-mlu590/geneval_metrics.json`.
