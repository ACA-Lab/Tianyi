# Juggernaut XL v9 (M001758)

The [pinned SDXL pipeline](../../../models/juggernaut_xl_v9/config.json) runs in FP16 with FP32 VAE decoding at 512 × 512 with 50 DDPM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/juggernaut_xl_v9/run.sh --prompt 'a photo of a bench' --output /outputs/juggernaut_xl_v9.png
python3 evaluation/geneval/evaluate_MLU590.py --model juggernaut_xl_v9
```

The archived MLU590 GenEval100 score was **0.84375**. The evaluation uses the first 100 official prompts and seeds 42–141.
