# Krea 2 Turbo on MLU590

Krea 2 Turbo is the distilled text-to-image model in the Krea 2 family. It generates 1024 × 1024 images in eight FlowMatch Euler steps with guidance 0. The transformer and Qwen3-VL encoder run in BF16, and the Qwen Image VAE decodes in FP32. CPU offload moves each component to the MLU when it runs.

## Inference

The first run downloads the original checkpoint from a pinned ModelScope revision. The Qwen encoder and VAE come from Hugging Face. [Checkpoint](https://modelscope.cn/models/krea/Krea-2-Turbo)

```bash
bash tianyi/platforms/MLU_590/krea_2_turbo/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_turbo/bench.png
```

## Evaluation

GenEval generates the first 100 images with CPU seeds 42–141 and scores them on CPU. The archived MLU590 run scored **0.9625**.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_turbo
```
