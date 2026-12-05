# RealVisXL V3.0 Turbo (M001819)

The [Hugging Face checkpoint](https://huggingface.co/SG161222/RealVisXL_V3.0_Turbo/tree/62e0db9120186c08f6e9f1b6bf91ec2964ecbc7a) uses the pinned [ModelScope SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) configuration. It runs in FP32 at 1024 × 1024 with five DPM++ SDE Karras steps and guidance 2.

```bash
bash tianyi/platforms/MLU_590/realvis_xl_v3_0_turbo/run.sh --prompt 'a photo of a bench' --output /outputs/realvis.png
python3 evaluation/geneval/evaluate_MLU590.py --model realvis_xl_v3_0_turbo
```

The archived MLU590 GenEval100 score was **0.81250**. The evaluation uses the first 100 official prompts and seeds 42–141.
