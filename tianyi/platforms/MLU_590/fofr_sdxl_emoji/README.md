# fofr SDXL Emoji on MLU590

[fofr SDXL Emoji](https://huggingface.co/fofr/sdxl-emoji/tree/d9adbc1e6d65aa36c5571da9340c53730a4f4eff) is an emoji-style LoRA for SDXL Base 1.0. Its weights match the SvenN release. Both platforms use the same loader to convert the original attention processor keys and activate all 560 UNet LoRA layers.

## Inference

Run from the repository root. The first run downloads the SDXL base from ModelScope and the LoRA from Hugging Face. The [A100 configuration](../../../models/fofr_sdxl_emoji/config.json) uses FP16, 512 × 512 images, 50 Euler steps and guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/fofr_sdxl_emoji/run.sh \
    --prompt 'an emoji of a smiling cat' --seed 42 --output /outputs/emoji.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fofr_sdxl_emoji
```

[GenEval](../../../../evaluation/geneval/README.md) keeps all 100 prompts unchanged and uses the default LoRA scale of 1 with CPU seeds 42–141. The author's illustration uses learned tokens and a scale of 0.8. The paired run with the identical SvenN weights scored **0.78750** on A100 and **0.79375** on MLU590.
