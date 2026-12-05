# Segmind Small SD (M001802)

The [pinned Diffusers pipeline](../../../models/small_sd/config.json) runs in FP16 at 512 × 512 with 50 DEIS steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/small_sd/run.sh --prompt 'a photo of a bench' --output /outputs/small_sd.png
python3 evaluation/geneval/evaluate_MLU590.py --model small_sd
```

The archived MLU590 GenEval100 score was **0.73750**. The evaluation uses the first 100 official prompts and seeds 42–141.
