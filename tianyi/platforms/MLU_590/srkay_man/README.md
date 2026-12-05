# SrKay-Man (M002263)

The [pinned Diffusers pipeline](../../../models/srkay_man/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/srkay_man/run.sh --prompt 'a photo of a bench' --output /outputs/srkay_man.png
python3 evaluation/geneval/evaluate_MLU590.py --model srkay_man
```

The archived MLU590 GenEval100 score was **0.53750**. The evaluation uses the first 100 official prompts and seeds 42–141.
