# Finegrain Product Placement on MLU590

Place an RGBA product cutout inside an XYXY box on the original scene.
The author toolbox uses FLUX.1 Kontext and the rank-8 placement LoRA
with 28 BF16 steps. The runner fetches the base weights from ModelScope
and the adapter from Hugging Face.
[Author toolbox](https://github.com/finegrain-ai/finegrain-toolbox/tree/2b2af644d4420728541baf7ceef125e10708c800)

Put the scene and cutout in `outputs`, then run from the repository root.

```bash
bash tianyi/platforms/MLU_590/finegrain_product_placement/run.sh \
  --scene /outputs/room.jpg --reference /outputs/product.png \
  --bbox 40 100 280 440 --seed 42 --output /outputs/placement.png
```

The evaluation pairs Dollar Street scenes with ABO cutouts and scores
50 placements with the ImgEdit Judge.
[Evaluation protocol](../../../../evaluation/finegrain_placement/README.md)

```bash
python3 evaluation/finegrain_placement/evaluate_MLU590.py --model finegrain_product_placement
```
