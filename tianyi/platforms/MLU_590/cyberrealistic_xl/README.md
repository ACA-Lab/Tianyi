# CyberRealistic XL V10 on MLU590

CyberRealistic XL V10 is an SDXL checkpoint for photorealistic text-to-image generation. The launcher fetches the author's FP16 checkpoint and the pinned SDXL base configuration. It uses the archived 512 × 512 GenEval preset with 20 Euler steps, guidance 7, and the checked CPU approximation of the seeded CUDA initial noise.

[Checkpoint](https://huggingface.co/cyberdelia/CyberRealisticXL/tree/c04ae13b465d19763561a834d625a3d504a4f315) · [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)

## Inference

```sh
tianyi/platforms/MLU_590/cyberrealistic_xl/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cyberrealistic_xl
```

The 100-prompt GenEval runs scored 0.86875 on both A100 and MLU590.
