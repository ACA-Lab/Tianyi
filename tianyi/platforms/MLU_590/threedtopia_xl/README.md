# 3DTopia-XL on MLU590

3DTopia-XL reconstructs a textured 3D mesh from one image. The single-view
checkpoint uses 25 DDIM steps at CFG 6 and exports a PBR GLB through a
256-resolution marching-cubes grid.
[Model card](https://huggingface.co/3DTopia/3DTopia-XL)

```bash
bash tianyi/platforms/MLU_590/threedtopia_xl/run.sh \
    --image object.png --seed 42 --output /outputs/object.glb
```

The GSO evaluator reconstructs the same five RGB-D fixtures as A100 and scores
the generated mesh vertices with the sampled symmetric squared Chamfer metric.

```bash
python3 evaluation/gso_geometry/evaluate_MLU590.py --model threedtopia_xl
```
