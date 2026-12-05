# SDXL Base 0.9 (M001924)

The [pinned pipeline](../../../models/sdxl_base_0_9/config.json) uses FP16 with an FP32 VAE, 512 × 512, 50 Euler steps and guidance 7.5. Accept the checkpoint terms on Hugging Face and export `HF_TOKEN`.

```bash
bash tianyi/platforms/MLU_590/sdxl_base_0_9/run.sh --prompt 'a photo of a bench' --output /outputs/sdxl_base_0_9.png
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_base_0_9
```

Archived MLU590 GenEval100 score **0.32500**.
