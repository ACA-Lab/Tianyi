# Plushie Kontext LoRA on MLU590

Plushie turns the subject of a photo into a soft toy. The runner adds
`Convert to plushie style` to the instruction and passes the full RGB
image to FLUX.1 Kontext. The pipeline chooses the output size from
the image aspect ratio, up to 1,048,576 pixels.

## Inference

The first run downloads the [BF16 base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)
and [Plushie LoRA](https://huggingface.co/fal/Plushie-Kontext-Dev-LoRA/tree/e0fd0c8adcac5e3d1a6b1e6276332fdf31bd2e45).
Both platforms use a CPU generator and the [same sampling settings](../../../models/plushie_kontext_lora/config.json)
of 28 FlowMatch Euler steps and guidance 2.5.

Example input · [avatar.png](../../../models/plushie_kontext_lora/avatar.png)

```bash
bash tianyi/platforms/MLU_590/plushie_kontext_lora/run.sh \
  --image /workspace/tianyi/models/plushie_kontext_lora/avatar.png \
  --prompt 'Turn the character into a plush toy.' \
  --seed 42 --output /outputs/plushie_kontext_lora/toy.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model plushie_kontext_lora
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored all 50 edits
against the original instructions. The mean was **2.55/5 (0.510)** on
MLU590 and **2.48/5 (0.496)** on A100. Rescoring the A100 images on
MLU590 gave 0.494, with dimension scores changing on 11 images.
