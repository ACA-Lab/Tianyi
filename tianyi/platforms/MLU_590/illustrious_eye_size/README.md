# Illustrious EyeSize on MLU590

EyeSize is a LoRA that adjusts eye size in illustrations generated with
Illustrious. The adapter stays separate from the UNet at scale 0.8. The UNet
rounds the GroupNorm mean and inverse standard deviation to FP16 before applying
the scale and bias in FP32. The VAE decodes in FP32.

## Inference

Run from the repository root. The first run downloads
[Illustrious](https://huggingface.co/calcuis/illustrious/tree/869ad890d195b199a875a3db8951705ae61cb69e),
[EyeSize](https://huggingface.co/Emanon14/LoRA/tree/384e752dea5260b8b52c3b455a7a05141f9f1365)
and the [SDXL configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c).
The [shared settings](../../../models/illustrious_eye_size/config.json) use 50
Euler steps at 512 × 512, guidance 7.5, an empty negative prompt and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/illustrious_eye_size/run.sh \
    --prompt 'a portrait of a painter' --seed 42 --output /outputs/illustrious_eye_size/painter.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model illustrious_eye_size
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. The CPU evaluator counted 63/80 single-object and 5/20 two-object prompts
as correct. Mean accuracy was **0.51875** on MLU590 and **0.50625** on A100.
