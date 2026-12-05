# Counterfeit V3.0 (M000764)

Inference uses 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU generator. The MLU run uses Counterfeit-V3.0.safetensors and the original SD 1.5 configuration.

```bash
bash tianyi/platforms/MLU_590/counterfeit_v3_0/run.sh --prompt 'a photo of a bench' --output /outputs/counterfeit_v3_0.png
python3 evaluation/geneval/evaluate_MLU590.py --model counterfeit_v3_0
```

The archived MLU590 GenEval100 score was **0.72500**. The evaluation uses the first 100 official prompts and seeds 42–141.
