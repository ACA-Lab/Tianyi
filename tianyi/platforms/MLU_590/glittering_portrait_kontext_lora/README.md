# Glittering Portrait Kontext LoRA on MLU590

This LoRA applies a glitter portrait style to an input image. It uses the
BF16 FLUX.1 Kontext [dev] base and adds the author's `Glittering Portrait`
trigger to the edit instruction. The runner uses 512 × 512 inputs, 20
FlowMatch Euler steps, and guidance 3.5.
[Model card](https://huggingface.co/ilkerzgi/Glittering-Portrait-Kontext-Dev-Lora)

Example input · [portrait.jpg](../../../models/glittering_portrait_kontext_lora/portrait.jpg)

```bash
bash tianyi/platforms/MLU_590/glittering_portrait_kontext_lora/run.sh \
  --image /workspace/tianyi/models/glittering_portrait_kontext_lora/portrait.jpg \
  --prompt 'Add glitter around the eyes.' \
  --seed 42 --output /outputs/glitter.png
```

Run the 50-image ImgEdit benchmark with the A100 fixtures and judge rubric.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model glittering_portrait_kontext_lora
```
