# Waifu Diffusion 1.5 Beta 3 (M002191)

The [pinned pipeline](../../../models/wd_1_5_beta3/config.json) runs in FP16 at 512 × 512 with 50 DPM-Solver++ steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/wd_1_5_beta3/run.sh --prompt 'a photo of a bench' --output /outputs/waifu-beta3.png
python3 evaluation/geneval/evaluate_MLU590.py --model wd_1_5_beta3
```

The archived MLU590 GenEval100 score was **0.64375**. The evaluation uses the first 100 official prompts and seeds 42–141.
