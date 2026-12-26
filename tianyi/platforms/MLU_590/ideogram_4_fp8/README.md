# Ideogram 4 FP8 on MLU590

[Ideogram 4 FP8](https://huggingface.co/ideogram-ai/ideogram-4-fp8/tree/ee79a7237b519f1402ceacf952f30c8a31ec5073) is a text-to-image model with separate transformers for the conditional and unconditional passes. It uses the [A100 sampling settings](../../../models/ideogram_4_fp8/config.json) of 512 × 512 pixels, 50 FlowMatch Euler steps and guidance 7.5.

## Inference

Accept the model terms on Hugging Face and set `HF_TOKEN` before the first download. The loader expands the FP8 weights to FP16 on CPU and keeps the per-row scales in FP32. Both platforms draw the initial noise on CPU. The MLU runs the text encoder, both transformers and the decoder.

```sh
bash tianyi/platforms/MLU_590/ideogram_4_fp8/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/ideogram_4_fp8/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 official prompts and seeds 42–141. The CPU scorer counted 43/80 single-object and 5/20 two-object matches on MLU590. The mean accuracy was **0.39375** on MLU590 and **0.41250** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ideogram_4_fp8
```
