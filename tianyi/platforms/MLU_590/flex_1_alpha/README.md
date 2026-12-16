# Flex.1-alpha on MLU590

Flex.1-alpha is a text-to-image model. The [Hugging Face checkpoint](https://huggingface.co/ostris/Flex.1-alpha/tree/5dd0b1bc2a9421b891abcf7c9218993f696dd550) contains the denoiser, text encoders and VAE. The first run downloads this file to the Hugging Face cache.

## Inference

Run from the repository root with the shared MLU590 image. The [A100 workflow](../../../models/flex_1_alpha/workflow.json) uses ComfyUI 0.18.5, 28 Euler steps with the simple schedule, FLUX guidance 3.5 and sampler CFG 1. The CPU seeds the noise and the MLU generates a 1024 × 1024 image.

```sh
bash tianyi/platforms/MLU_590/flex_1_alpha/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/flex_1_alpha/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141. The CPU detector scores 80 single-object and 20 two-object images. The final score is the mean of the two category accuracies. MLU590 scored **0.7625** and A100 scored **0.7875**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flex_1_alpha
```
