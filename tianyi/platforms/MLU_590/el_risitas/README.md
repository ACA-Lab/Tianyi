# El Risitas (M000656)

The [pinned Diffusers pipeline](../../../models/el_risitas/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/el_risitas/run.sh --prompt 'a photo of a bench' --output /outputs/el_risitas.png
python3 evaluation/geneval/evaluate_MLU590.py --model el_risitas
```

The archived MLU590 GenEval100 score was **0.55625**. The evaluation uses the first 100 official prompts and seeds 42–141.
