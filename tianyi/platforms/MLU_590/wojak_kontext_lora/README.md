# Wojak Kontext LoRA on MLU590

This FLUX.1 Kontext [dev] LoRA turns images into Wojak-style line drawings.
The runner adds the author's `Convert to wojak style drawing` trigger.
It uses 512 × 512 inputs, 20 FlowMatch Euler steps, and guidance 3.5.
[Model card](https://huggingface.co/fal/Wojak-Kontext-Dev-LoRA)

```bash
bash tianyi/platforms/MLU_590/wojak_kontext_lora/run.sh \
    --image portrait.png --prompt 'Keep the original expression.' \
    --seed 42 --output /outputs/drawing.png
```

The same 50 ImgEdit fixtures and judge rubric are used on MLU590 and A100.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model wojak_kontext_lora
```
