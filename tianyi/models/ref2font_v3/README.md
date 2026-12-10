# Ref2Font V3

Generate a 71-character Latin atlas from an `Aa` style reference. The launcher applies the V3 LoRA to the verified FLUX.2 Klein 9B base in BF16, with sequential CPU offload on one A100. The default prompt requests 1280 × 1280 output at 25 steps and guidance 2.5. [LoRA](https://huggingface.co/SnJake/Ref2Font/tree/bc517b3993f7345dc1057f29dadc38d8c5315376) · [Base checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-9B/files?Revision=429fffab3014811a56c21359f408a155e0bda9e1)

Example input · [Aa.png](Aa.png)

```bash
GPU_ID=0 tianyi/models/ref2font_v3/run.sh \
  --image /workspace/tianyi/models/ref2font_v3/Aa.png --seed 42 --output /outputs/atlas.png
```

See the [paired atlas evaluation](../../../evaluation/ref2font_atlas/) for the three font fixtures and glyph scoring.
