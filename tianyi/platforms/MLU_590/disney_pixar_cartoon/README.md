# Disney Pixar Cartoon (M001944)

The [pinned Diffusers pipeline](../../../models/disney_pixar_cartoon/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/disney_pixar_cartoon/run.sh --prompt 'a photo of a bench' --output /outputs/disney_pixar_cartoon.png
python3 evaluation/geneval/evaluate_MLU590.py --model disney_pixar_cartoon
```

The archived MLU590 GenEval100 score was **0.61250**. The evaluation uses the first 100 official prompts and seeds 42–141.
