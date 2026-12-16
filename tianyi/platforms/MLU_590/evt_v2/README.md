# Evt V2 on MLU590

Evt V2 is a Stable Diffusion checkpoint for illustrated images.
The text encoder and UNet run in FP16. The VAE decodes in FP32.
GroupNorm rounds the mean and reciprocal standard deviation to FP16 before applying the scale and bias in FP32.

## Inference

Run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/haor/Evt_V2/tree/bdfa477921d1df6704633c34772f27daa1137da4) from Hugging Face.
The [A100 configuration](../../../models/evt_v2/config.json) sets
512 × 512 resolution, 50 DDIM steps and guidance 7.5. Both platforms
generate the initial noise on the CPU.

```bash
bash tianyi/platforms/MLU_590/evt_v2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/evt_v2/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model evt_v2
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU evaluator averages the accuracies for 80 single-object and 20 two-object prompts.
The two platforms both scored **0.7875**.
