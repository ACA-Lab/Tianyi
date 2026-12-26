# SvenN SDXL Emoji on MLU590

[SvenN SDXL Emoji](https://huggingface.co/SvenN/sdxl-emoji/tree/e9181e87e94a02978490cb3975b1549b0e33559f)
gives SDXL images the look of emoji. The adapter runs at strength 0.8. The MLU UNet rounds GroupNorm statistics to FP16.

## Inference

The launcher downloads SDXL Base 1.0 from ModelScope and the adapter from Hugging Face.
It runs 50 Euler steps at 512 × 512 with guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/svenn_sdxl_emoji/run.sh --prompt 'a smiling sun' --seed 42 --output /outputs/sun.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model svenn_sdxl_emoji
```
