# FlashSDXL (M000925)

FlashSDXL fuses its [pinned LoRA](../../../models/flash_sdxl/config.json) into the SDXL FP16 base. The archived run used 512 × 512, 50 LCM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/flash_sdxl/run.sh --prompt 'a photo of a bench' --output /outputs/flash_sdxl.png
python3 evaluation/geneval/evaluate_MLU590.py --model flash_sdxl
```

Archived MLU590 GenEval100 score **0.00625**.
