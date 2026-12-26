# RealVisXL V3.0 Turbo on MLU590

RealVisXL V3.0 Turbo is a text-to-image model based on SDXL. The launcher downloads the [checkpoint from Hugging Face](https://huggingface.co/SG161222/RealVisXL_V3.0_Turbo/tree/62e0db9120186c08f6e9f1b6bf91ec2964ecbc7a) and uses the [SDXL base configuration from ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).

## Inference

The FP32 pipeline generates a 1024 × 1024 image with five DPM++ SDE Karras steps and guidance 2.

```bash
bash tianyi/platforms/MLU_590/realvis_xl_v3_0_turbo/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/realvis_xl_v3_0_turbo/sample.png
```

## GenEval

The evaluator uses the first 100 prompts and seeds 42–141. Images are generated on MLU590 and scored on CPU in the same Docker image. The [GenEval](../../../../evaluation/geneval/README.md) score was **0.81250** on MLU590 and **0.81875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model realvis_xl_v3_0_turbo
```
