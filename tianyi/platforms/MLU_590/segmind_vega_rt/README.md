# Segmind VegaRT (M001800)

The [pinned LoRA](../../../models/segmind_vega_rt/config.json) is fused into Segmind-Vega FP16 for 1024 × 1024 generation with four LCM steps.

```bash
bash tianyi/platforms/MLU_590/segmind_vega_rt/run.sh --prompt 'a photo of a bench' --output /outputs/segmind_vega_rt.png
python3 evaluation/geneval/evaluate_MLU590.py --model segmind_vega_rt
```

Archived MLU590 GenEval100 score **0.66250**.
