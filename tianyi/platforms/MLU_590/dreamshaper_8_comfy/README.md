# DreamShaper 8 ComfyUI on MLU590

DreamShaper 8 is a Stable Diffusion 1.5 checkpoint for text-to-image generation. This launcher downloads the pruned checkpoint and uses the A100 ComfyUI workflow. The 512 × 768 preset uses CLIP skip 2, 30 DPM++ 2M steps with the Karras schedule and guidance 7. MLU590 runs the FP16 denoiser and the BF16 VAE. [Checkpoint](https://huggingface.co/Lykon/DreamShaper/tree/228d79cb20811466f5c5710aa91f05dabd0b8a14)

## Inference

```sh
tianyi/platforms/MLU_590/dreamshaper_8_comfy/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dreamshaper_8_comfy
```

The 100-prompt GenEval run scored 0.84375 on A100 and 0.81875 on MLU590.
