# Finegrain Product Placement

Place a transparent product cutout into an XYXY rectangle in the unscaled
scene. The archived run used one A100 and encoded the instruction before
loading FLUX.1 Kontext, then ran 28 steps in BF16 with the rank-8 placement
LoRA. The launcher uses the shared `a100-cu124` image and downloads the author
toolbox and checkpoints.

Example inputs · [room.jpg](room.jpg) · [product.png](product.png)

```bash
bash tianyi/models/finegrain_product_placement/run.sh \
    --scene /workspace/tianyi/models/finegrain_product_placement/room.jpg --reference /workspace/tianyi/models/finegrain_product_placement/product.png \
    --bbox 40 100 280 440 --seed 42 --output outputs/placement.png
python3 -m evaluation.finegrain_placement.evaluate --model finegrain_product_placement
```

The archived run `M000661-edit-11` scored **4.32 / 5 = 0.864**.
[Evaluation](../../../evaluation/finegrain_placement/README.md) · [Author toolbox](https://github.com/finegrain-ai/finegrain-toolbox/tree/2b2af644d4420728541baf7ceef125e10708c800) · [LoRA and license](https://huggingface.co/finegrain/finegrain-product-placement-lora/tree/09dfb581883a842a4e8ed0596462365f9397d285)
