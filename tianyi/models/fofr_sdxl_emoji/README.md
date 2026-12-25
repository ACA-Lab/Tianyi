# fofr SDXL Emoji on A100

[fofr SDXL Emoji](https://huggingface.co/fofr/sdxl-emoji/tree/d9adbc1e6d65aa36c5571da9340c53730a4f4eff) is a LoRA for drawing emoji with SDXL Base 1.0. The loader converts the original UNet attention keys before applying the LoRA at strength 0.8.

## Inference

The first run downloads SDXL Base from ModelScope and the adapter from Hugging Face. The sampler runs 50 Euler steps at 512 × 512 with guidance 7.5.

```sh
bash tianyi/models/fofr_sdxl_emoji/run.sh \
    --prompt 'an emoji of a smiling cat' --seed 42 --output /outputs/emoji.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts without adding trigger words. Seeds run from 42 to 141. The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model fofr_sdxl_emoji
```
