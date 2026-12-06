# Finegrain product placement evaluation

The frozen set pairs 10 real indoor scenes from Dollar Street with five
Amazon Berkeley Objects (CVPR 2022) product photographs, covering all 50
scene–product combinations. A box in each scene specifies where to place the
product. The evaluator rebuilds the cutouts and box guides from the public
assets. The ImgEdit Judge sees the scene, product cutout, box guide, and edited
output in that order. It scores placement compliance, visual naturalness, and
physical and detail integrity.

```bash
python3 -m evaluation.finegrain_placement.evaluate --model finegrain_product_placement
```

The 50 results contribute equally to the raw 1–5 mean, which is divided by 5
for the reported score.

On MetaX C500, build the shared image and set `MUXI_RENDER_DEVICE` before evaluating the same 50 placements. [C500 inference setup](../../tianyi/platforms/MUXI_C500/finegrain_product_placement/README.md)

```sh
python3 -m evaluation.finegrain_placement.evaluate_MUXIC500 --model finegrain_product_placement
```

[Photographer credits, source URLs and licenses](sources.json)
