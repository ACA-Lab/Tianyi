# FLUX Dev Panorama 2 (M000933)

The [pinned LoRA](../../../models/flux_dev_panorama_2/config.json) runs with FLUX.1-dev at 512 × 512, 50 steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/flux_dev_panorama_2/run.sh --prompt 'a photo of a bench' --output /outputs/flux_dev_panorama_2.png
python3 evaluation/geneval/evaluate_MLU590.py --model flux_dev_panorama_2
```

Archived MLU590 GenEval100 score **0.83750**.
