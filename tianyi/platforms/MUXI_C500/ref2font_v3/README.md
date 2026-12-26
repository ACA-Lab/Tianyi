# Ref2Font V3

Ref2Font V3 generates a 71-character Latin atlas from an `Aa` style reference.
C500 and A100 use the same BF16 FLUX.2 Klein 9B base, V3 LoRA, 25 steps and CPU
seeded generator. The distilled pipeline receives the recorded guidance value
of 2.5 and runs with its built-in guidance.
[LoRA weights](https://huggingface.co/SnJake/Ref2Font/tree/bc517b3993f7345dc1057f29dadc38d8c5315376) · [Base checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-9B/files?Revision=429fffab3014811a56c21359f408a155e0bda9e1)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's
render node. The launcher downloads both checkpoints on first use.

Example input · [Aa.png](../../../models/ref2font_v3/Aa.png)

```sh
bash tianyi/platforms/MUXI_C500/ref2font_v3/run.sh \
  --image /workspace/tianyi/models/ref2font_v3/Aa.png --seed 42 \
  --output /outputs/ref2font-atlas.png
```

The evaluation renders three reference fonts and scores glyph masks in their
matching atlas cells. The archived mean glyph IoU was 0.092566 on C500 and
0.092312 on A100. [Font fixtures and evaluation](../../../../evaluation/ref2font_atlas/README.md)

```sh
python3 -m evaluation.ref2font_atlas.evaluate_MUXIC500
```
