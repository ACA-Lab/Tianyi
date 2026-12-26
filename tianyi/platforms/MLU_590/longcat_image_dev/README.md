# LongCat-Image-Dev on MLU590

[LongCat-Image-Dev](https://huggingface.co/meituan-longcat/LongCat-Image-Dev) is a text-to-image model. The launcher downloads the [pinned Diffusers checkpoint](../../../models/longcat_image_dev/config.json) from Hugging Face and runs it in BF16 on MLU590.

## Inference

Generate a 1344 × 768 image in 50 steps with guidance 4. The pipeline keeps CFG renormalization enabled and uses your prompt without rewriting it.

```bash
bash tianyi/platforms/MLU_590/longcat_image_dev/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/longcat_image_dev/bench.png
```

## [GenEval](../../../../evaluation/geneval/README.md)

On the first 100 prompts with seeds 42–141, LongCat scored **0.90000** on MLU590 and **0.92500** on A100. The MLU590 detector reproduced the original decision for every image.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model longcat_image_dev
```
