# Sketch to Image Kontext LoRA on MLU590

This FLUX.1 Kontext [dev] LoRA renders a sketch while following its structure.
The runner adds the author's sketch-to-image trigger to the description and
uses 512 × 512 inputs, 28 FlowMatch Euler steps, and guidance 3.5.
[Model card](https://huggingface.co/gokaygokay/Sketch-to-Image-Kontext-Dev-LoRA)

Example input · [drawing.png](../../../models/sketch_to_image_kontext_lora/drawing.png)

```bash
bash tianyi/platforms/MLU_590/sketch_to_image_kontext_lora/run.sh \
  --image /workspace/tianyi/models/sketch_to_image_kontext_lora/drawing.png \
  --prompt 'A wooden bench in a park in autumn.' \
  --seed 42 --output /outputs/living-room.png
```

The evaluator uses the same 50 ImgEdit inputs and instructions as A100.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model sketch_to_image_kontext_lora
```
