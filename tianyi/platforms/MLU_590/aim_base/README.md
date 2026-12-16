# AiM Base on MLU590

[AiM Base](https://huggingface.co/hp-l33/aim-base/tree/8ffc6838da82ea7c307166f2656730a6a4a62dfa) uses a 24-layer Mamba model with a hidden size of 768 to predict image tokens. A vector-quantized decoder converts them into a 256 × 256 image. The seed determines the ImageNet class and token draws.

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the checkpoint from Hugging Face. The [AiM sampler](../../../models/aim_imagenet.py) uses temperature 1, top-k 600, top-p 0.98 and guidance scale 5.

```sh
bash tianyi/platforms/MLU_590/aim_base/run.sh --seed 42 --output-dir /outputs/aim_base
```

The output directory contains the PNG and a `samples.jsonl` file with its seed and class ID.

## Evaluation

```sh
python3 evaluation/imagenetv2_kid/evaluate_MLU590.py --model aim_base
```

The [ImageNetV2 evaluation](../../../../evaluation/imagenetv2_kid/README.md) generates 100 images with seeds 42–141 on one MLU. Clean-FID computes KID on the CPU against the 10,000 images in the matched-frequency split.
