# GigaTIME

GigaTIME predicts 23 virtual multiplex immunofluorescence marker maps from an RGB H&E patch. It uses the author's UNet++ in FP32 with 256 × 256 windows and the same sigmoid threshold of 0.5 as the A100 run. [Author code](https://github.com/prov-gigatime/GigaTIME/tree/acc49b2567fd15ce95b5a82caaab5f0a295b88f7) · [Published checkpoint](https://modelscope.cn/models/prov-gigatime/GigaTIME)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's render node.

Example input · [synthetic-he-patch.png](../../../models/gigatime/synthetic-he-patch.png)

```sh
bash tianyi/platforms/MUXI_C500/gigatime/run.sh \
  --image /workspace/tianyi/models/gigatime/synthetic-he-patch.png \
  --output-dir /outputs/masks
```

The output is a channel-first NumPy array containing binary marker masks. The separate evaluator uses 50 released H&E and COMET pairs. The archived finite-pair Pearson means were 0.43281253 on C500 and 0.43281242 on A100. [Dataset and evaluation](../../../../evaluation/gigatime/README.md)

```sh
python3 -m evaluation.gigatime.evaluate_MUXIC500
```
