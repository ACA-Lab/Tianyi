# Protogen x5.8 (M000450)

The [pinned Diffusers pipeline](../../../models/protogen_x5_8/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/protogen_x5_8/run.sh --prompt 'a photo of a bench' --output /outputs/protogen_x5_8.png
python3 evaluation/geneval/evaluate_MLU590.py --model protogen_x5_8
```

The archived MLU590 GenEval100 score was **0.74375**. The evaluation uses the first 100 official prompts and seeds 42–141.
