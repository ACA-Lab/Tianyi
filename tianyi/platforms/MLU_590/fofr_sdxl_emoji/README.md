# fofr SDXL Emoji on MLU590

[fofr SDXL Emoji](https://huggingface.co/fofr/sdxl-emoji/tree/d9adbc1e6d65aa36c5571da9340c53730a4f4eff) is a LoRA for drawing emoji with SDXL Base 1.0. The [shared loader](../../../models/svenn_sdxl_emoji/infer.py) applies the fofr weights at strength 0.8. The MLU adapter uses FP32 for group normalization.

## Inference

The first run downloads SDXL Base from ModelScope and the adapter from Hugging Face. The sampler runs 50 Euler steps at 512 × 512 with guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/fofr_sdxl_emoji/run.sh \
    --prompt 'an emoji of a smiling cat' --seed 42 --output /outputs/emoji.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts without adding trigger words. Seeds run from 42 to 141. The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fofr_sdxl_emoji
```
