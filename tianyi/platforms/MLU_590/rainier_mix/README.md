# RainierMix on MLU590

RainierMix is a Stable Diffusion 1.5 checkpoint. The MLU590 entry uses the published Diffusers weights with an FP16 UNet and text encoder and FP32 VAE decoding. It shares the A100 settings of 512 × 512, 50 DDIM steps, guidance 7.5, CLIP skip 2 and CPU seeds. [Model release](https://huggingface.co/Hemlok/RainierMix/tree/46f8c7f9d4fc343ed31cc3411cca43c65b78f3d9)

## Inference

```sh
tianyi/platforms/MLU_590/rainier_mix/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model rainier_mix
```

The MLU590 retest scored **0.75625** on 100 prompts.
