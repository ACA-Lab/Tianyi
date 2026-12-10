# TwinFlow Z-Image-Turbo on MLU590

TwinFlow Z-Image-Turbo is a few-step text-to-image model. This runner downloads the pinned experimental checkpoint and generates 768 × 1024 images with the author's UnifiedSampler, four steps and CFG 0. The model runs in BF16 on MLU590. The sampler keeps its original FP64 integration on the CPU. [Model weights](https://huggingface.co/inclusionAI/TwinFlow-Z-Image-Turbo/tree/bbb3e268784ed4349a49ca74a22fff1c29fb0646)

## Inference

```sh
bash tianyi/platforms/MLU_590/twinflow_z_image_turbo/run.sh --prompt 'A small red boat beside a wooden pier' --seed 42 --output /outputs/twinflow.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model twinflow_z_image_turbo
```

The evaluator generates one image for each of the first 100 GenEval prompts.
