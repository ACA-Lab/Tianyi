# Realistic Vision v5.1 (M001948)

The [pinned Diffusers pipeline](../../../models/realistic_vision_v51/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/realistic_vision_v51/run.sh --prompt 'a photo of a bench' --output /outputs/realistic_vision_v51.png
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v51
```

The archived MLU590 GenEval100 score was **0.82500**. The evaluation uses the first 100 official prompts and seeds 42–141.
