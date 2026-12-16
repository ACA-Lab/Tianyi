# Softpasty FLUX Dev on MLU590

[Softpasty](https://huggingface.co/alvdansen/softpasty-flux-dev/tree/aeeeb212bcf49d125d2659d0d2e16aa0e9727acd) is a text-to-image LoRA for FLUX.1-dev. The [A100 configuration](../../../models/softpasty_flux_dev/config.json) applies it at scale 1 and generates a 512 × 512 image in 20 steps with guidance 3.5.

## Inference

Run from the repository root in the shared MLU590 image. The loader downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the LoRA from Hugging Face. The active component runs in BF16 on the MLU. Inactive components stay in host memory. Initial noise uses the [shared A100 tables](../chronoedit_14b/README.md#inference).

```sh
bash tianyi/platforms/MLU_590/softpasty_flux_dev/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/softpasty_flux_dev/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts unchanged, with seeds 42–141. The CPU detector scored **0.65625** on MLU590 images and **0.68125** on A100 images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model softpasty_flux_dev
```
