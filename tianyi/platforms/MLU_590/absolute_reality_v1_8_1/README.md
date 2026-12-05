# AbsoluteReality v1.8.1 (M000508)

The [pinned Diffusers pipeline](../../../models/absolute_reality_v1_8_1/config.json) runs in FP16 at 512 × 512 with 50 DDIM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/absolute_reality_v1_8_1/run.sh --prompt 'a photo of a bench' --output /outputs/absolute_reality_v1_8_1.png
python3 evaluation/geneval/evaluate_MLU590.py --model absolute_reality_v1_8_1
```

The archived MLU590 GenEval100 score was **0.87500**. The evaluation uses the first 100 official prompts and seeds 42–141.
