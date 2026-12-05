# Replicant test01 (M000766)

Inference uses 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU generator. The SD 2.1 checkpoint uses FP32 VAE decoding. The archive reports 0.00625 on both A100 and MLU590.

```bash
bash tianyi/platforms/MLU_590/replicant_test01/run.sh --prompt 'a photo of a bench' --output /outputs/replicant_test01.png
python3 evaluation/geneval/evaluate_MLU590.py --model replicant_test01
```

The archived MLU590 GenEval100 score was **0.00625**. The evaluation uses the first 100 official prompts and seeds 42–141.
