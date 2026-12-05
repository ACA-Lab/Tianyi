# Hasbulla (M000332)

Inference uses 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/hasbulla/run.sh --prompt 'a photo of a bench' --output /outputs/hasbulla.png
python3 evaluation/geneval/evaluate_MLU590.py --model hasbulla
```

The archived MLU590 GenEval100 score was **0.71875**. The evaluation uses the first 100 official prompts and seeds 42–141.
