# SDXL Base 0.9 on MLU590

[SDXL Base 0.9](https://huggingface.co/stabilityai/stable-diffusion-xl-base-0.9/tree/ccb3e0a2bfc06b2c27b38c54684074972c365258) is the base text-to-image model from Stability AI’s SDXL 0.9 release. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. Accept the model license on Hugging Face and sign in before downloading the weights. The pipeline uses FP16 on MLU590 and decodes images in FP32.

```bash
bash tianyi/platforms/MLU_590/sdxl_base_0_9/run.sh \
    --prompt 'a photo of a stone bridge' --seed 42 --output /outputs/sdxl_base_0_9/sample.png
```

## GenEval

The [settings](../../../models/sdxl_base_0_9/config.json) match the A100 benchmark at 512 × 512 with 50 Euler steps, guidance 7.5 and seeds 42–141. GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.32500** on MLU590 and **0.31250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_base_0_9
```
