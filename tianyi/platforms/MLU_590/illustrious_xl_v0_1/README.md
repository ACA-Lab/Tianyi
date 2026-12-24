# Illustrious XL v0.1 on MLU590

Illustrious XL is an SDXL checkpoint for anime illustrations. The denoiser
and both text encoders use FP16. The VAE decodes the final image in FP32.

## Inference

From the repository root, run the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads the [checkpoint](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/tree/dca0dac303e6dc4b0c31d8001bc685b89b5d0204).
It generates a 512 × 512 image with 24 Euler ancestral steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/illustrious_xl_v0_1/run.sh \
    --prompt 'a watercolor illustration of a hillside village at sunrise' --seed 42 --output /outputs/illustrious_xl_v0_1.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The MLU generates one image per prompt. The CPU scores
the images in the same container image.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model illustrious_xl_v0_1
```
