# Finegrain Product Placement on MLU590

The author toolbox uses FLUX.1 Kontext and the rank-8 placement LoRA
with 28 BF16 steps. The runner fetches the base weights from ModelScope
and the adapter from Hugging Face.
[Author toolbox](https://github.com/finegrain-ai/finegrain-toolbox/tree/2b2af644d4420728541baf7ceef125e10708c800)

Example inputs · [room.jpg](../../../models/finegrain_product_placement/room.jpg) · [product.png](../../../models/finegrain_product_placement/product.png)

```bash
bash tianyi/platforms/MLU_590/finegrain_product_placement/run.sh \
  --scene /workspace/tianyi/models/finegrain_product_placement/room.jpg \
  --reference /workspace/tianyi/models/finegrain_product_placement/product.png \
  --bbox 40 100 280 440 --seed 42 --output /outputs/placement.png
```

The evaluation pairs Dollar Street scenes with ABO cutouts and scores
50 placements with the ImgEdit Judge.
[Evaluation protocol](../../../../evaluation/finegrain_placement/README.md)

```bash
python3 evaluation/finegrain_placement/evaluate_MLU590.py --model finegrain_product_placement
```
