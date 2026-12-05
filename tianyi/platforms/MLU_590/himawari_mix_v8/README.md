# HimawariMix v8 (M001320)

The [Hugging Face checkpoint and ModelScope SD1.5 configuration](../../../models/himawari_mix_v8/config.json) run in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/himawari_mix_v8/run.sh --prompt 'a photo of a bench' --output /outputs/himawari.png
python3 evaluation/geneval/evaluate_MLU590.py --model himawari_mix_v8
```

The archived MLU590 GenEval100 score was **0.71875**. The evaluation uses the first 100 official prompts and seeds 42–141.
