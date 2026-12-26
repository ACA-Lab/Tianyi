# Finegrain Product Placement on Ascend 910B

The [placement LoRA](https://huggingface.co/finegrain/finegrain-product-placement-lora) inserts an RGBA cutout into a scene. Give the box corners in pixels at the original scene resolution.

```bash
samples=/workspace/tianyi/models/finegrain_product_placement
bash tianyi/platforms/Ascend_910B/finegrain_product_placement/run.sh \
    --scene "$samples/room.jpg" --reference "$samples/product.png" \
    --bbox 40 100 280 440 --seed 42 --output /outputs/placement.png
```

[Evaluate all 50 pairs](../../../../evaluation/finegrain_placement/) of Dollar Street scenes and Amazon Berkeley Objects products.

```bash
python3 -m evaluation.finegrain_placement.evaluate_ascend910b --model finegrain_product_placement
```
