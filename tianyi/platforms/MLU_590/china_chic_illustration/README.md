# China Chic Illustration (M002085)

The [pinned Diffusers pipeline](../../../models/china_chic_illustration/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/china_chic_illustration/run.sh --prompt 'a photo of a bench' --output /outputs/china_chic_illustration.png
python3 evaluation/geneval/evaluate_MLU590.py --model china_chic_illustration
```

The archived MLU590 GenEval100 score was **0.66250**. The evaluation uses the first 100 official prompts and seeds 42–141.
