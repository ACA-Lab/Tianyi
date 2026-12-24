# SDXL EcomID on MLU590

[SDXL EcomID](https://huggingface.co/alimama-creative/SDXL-EcomID) combines a
text prompt with a face reference to make a product portrait. The first run
downloads the [weights and reference photo](../../../models/ecomid_sdxl/config.json).
The [InsightFace terms](https://github.com/deepinsight/insightface#license)
apply to the face models.

## Inference

```bash
bash tianyi/platforms/MLU_590/ecomid_sdxl/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [A100 workflow](../../../models/ecomid_sdxl/workflow.json) uses the fidelity
preset, InstantID weight 0.3 and ControlNet strength 0.8. Euler runs 50 steps
at 512 × 512 with CFG 7.5. Face analysis, EVA and PuLID projections run on the
CPU. The MLU runs the text encoders and UNet in FP16 and the VAE in FP32.

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model ecomid_sdxl
```

This [GenEval](../../../../evaluation/geneval) run uses the first 100 prompts,
seeds 42–141 and the same reference photo (`21.png`) for every prompt. The CPU
scorer averages accuracy across 80 single-object and 20 two-object prompts.
The score measures object presence.
