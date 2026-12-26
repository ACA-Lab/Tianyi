# e621 Rising v3 on MLU590

[e621 Rising v3](https://huggingface.co/hearmeneigh/e621-rising-v3/tree/7183029e206e39868883d42ea279b8b2b23047d3) is an SDXL checkpoint for illustrated animal characters. The MLU adapter matches the A100 rounding order in the text encoders and UNet. It keeps the checkpoint’s FP32 VAE upcast for decoding.

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the pinned Diffusers components from Hugging Face. The [A100 configuration](../../../models/e621_rising_v3/config.json) uses FP16, 50 Euler steps, guidance 7.5 and an empty negative prompt at 512 × 512.

```sh
bash tianyi/platforms/MLU_590/e621_rising_v3/run.sh \
    --prompt 'a red fox reading a book under an oak tree' --seed 42 --output /outputs/e621_rising_v3/fox.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model e621_rising_v3
```

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with CPU generator seeds 42–141 and one image per prompt. The CPU detector gave **0.20000** on MLU590, matching the A100 reference.
