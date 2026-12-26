# Illustrious XL v1.0 on MLU590

[Illustrious XL v1.0](https://huggingface.co/Liberata/illustrious-xl-v1.0/tree/9b8fa105b8f6a83f90704e16533debd5026582ec) is an SDXL checkpoint for illustration. The launcher downloads the pinned checkpoint and SDXL configuration from Hugging Face. It uses the A100 evaluation settings of FP16, 1024 × 1024 output, 30 Euler steps and guidance 7. The MLU590 UNet uses the GroupNorm implementation from the validated run.

## Inference

```sh
bash tianyi/platforms/MLU_590/illustrious_xl_v1_0/run.sh --prompt 'a watercolor illustration of a hillside village' --seed 42 --output /outputs/village.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model illustrious_xl_v1_0
```

The archived 100-prompt GenEval scores were 0.65000 on MLU590 and 0.63750 on A100.
