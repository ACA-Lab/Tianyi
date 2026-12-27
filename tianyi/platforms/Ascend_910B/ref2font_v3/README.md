# Ref2Font V3 on Ascend 910B

Generate a 71-character atlas from an `Aa` image. The [FLUX.2 Klein 9B base](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-9B) and [Ref2Font V3 LoRA](https://huggingface.co/SnJake/Ref2Font) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/ref2font_v3/run.sh --image tianyi/models/ref2font_v3/Aa.png --seed 42 --output /outputs/atlas.png
```

Render the [three reference fonts](../../../../evaluation/ref2font_atlas/) and score each glyph.

```bash
python3 -m evaluation.ref2font_atlas.evaluate_ascend910b
```
