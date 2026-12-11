# Anything v3.1 on MLU590

Anything v3.1 is a Stable Diffusion checkpoint for anime-style image generation. It uses the A100 GenEval settings of 512 × 512, 50 DDIM steps and guidance 7.5, with a CPU random generator. The UNet and text encoder run in FP16, and the VAE decodes in FP32. [Checkpoint](https://huggingface.co/Linaqruf/anything-v3-1/tree/907b769ec43b228c9943b4df5ea193d6e885f840)

## Inference

```sh
tianyi/platforms/MLU_590/anything_v3_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anything_v3_1
```
