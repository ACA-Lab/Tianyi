# Light Fix Kontext LoRA on MLU590

Light Fix is a FLUX.1 Kontext [dev] LoRA that adjusts the lighting of a
subject so it blends into the background. The runner adds the author's
`Fuse this image into background` trigger and uses 512 × 512 inputs,
20 FlowMatch Euler steps, and guidance 3.5.
[Model card](https://huggingface.co/gokaygokay/Light-Fix-Kontext-Dev-LoRA)

Example input · [portrait.jpg](../../../models/light_fix_kontext_lora/portrait.jpg)

```bash
bash tianyi/platforms/MLU_590/light_fix_kontext_lora/run.sh \
  --image /workspace/tianyi/models/light_fix_kontext_lora/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/relit.png
```

The evaluator runs the same 50-image ImgEdit benchmark as A100.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model light_fix_kontext_lora
```
