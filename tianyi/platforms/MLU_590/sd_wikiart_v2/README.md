# SD WikiArt v2 (M002139)

The [pinned Diffusers pipeline](../../../models/sd_wikiart_v2/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/sd_wikiart_v2/run.sh --prompt 'a photo of a bench' --output /outputs/sd_wikiart_v2.png
python3 evaluation/geneval/evaluate_MLU590.py --model sd_wikiart_v2
```

The archived MLU590 GenEval100 score was **0.63125**. The evaluation uses the first 100 official prompts and seeds 42–141.
