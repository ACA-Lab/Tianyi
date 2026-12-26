# Kontext Big Head LoRA on MLU590

This FLUX.1 Kontext LoRA exaggerates head size in an existing image. It uses the A100 ComfyUI graph with the native Kontext image scaling node, a 1024 × 1024 latent, and 28 Euler steps with the simple schedule. Sampling uses CFG 1, Flux guidance 2.5, and CPU-seeded noise. Access to the pinned [Kontext weights](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5b73edc910e96f4bf9588a4708e2b9a6d0755123) is required. The [adapter](https://huggingface.co/ostris/kontext_big_head_lora/tree/39720e84e81fa8818630714870c817ffe5f40512) downloads on first use.

## Inference

The runner adds the adapter's trigger phrase to the prompt.

Example input · [portrait.jpg](../../../models/kontext_big_head_lora/portrait.jpg)

```bash
tianyi/platforms/MLU_590/kontext_big_head_lora/run.sh \
  --image /workspace/tianyi/models/kontext_big_head_lora/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/big-head.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model kontext_big_head_lora
```

Both archived platforms scored 0.568 on the same 50 ImgEdit cases.
