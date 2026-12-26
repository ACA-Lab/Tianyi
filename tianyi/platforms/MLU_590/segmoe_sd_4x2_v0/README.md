# SegMoE SD 4×2 v0 on MLU590

SegMoE SD 4×2 is a Stable Diffusion text-to-image model with four experts. Each sparse block selects two experts. The MLU590 launcher uses Segmind's UNet builder, an FP16 UNet and text encoder, and FP32 VAE decoding. [Checkpoint](https://huggingface.co/segmind/SegMoE-SD-4x2-v0/tree/7a7d12be3031ff5c844c77d695bbe1af036e7b8c) · [SegMoE source](https://github.com/segmind/segmoe/tree/5fce95320f932aeb0991c9c0c31a3be72dbf7ce8)

## Inference

The shared image downloads the pinned checkpoint on first use. The default run generates 512 × 512 images with 50 DDPM steps and guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/segmoe_sd_4x2_v0/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/segmoe_sd_4x2_v0/bench.png
```

## Evaluation

GenEval generates images for the first 100 prompts on MLU590 and scores them on CPU. The archived run scored **0.79375**, with 79/80 single-object and 12/20 two-object images correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model segmoe_sd_4x2_v0
```
