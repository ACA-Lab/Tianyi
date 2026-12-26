# Finegrain Product Placement on MetaX C500

Finegrain inserts an RGBA product cutout into an XYXY box in the original scene. The runner uses the author's rank-8 LoRA, BF16 inference, 28 steps and a seeded CPU generator. It downloads the pinned FLUX.1 Kontext base from ModelScope and the LoRA from Hugging Face. [Base weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) · [Placement LoRA](https://huggingface.co/finegrain/finegrain-product-placement-lora/tree/09dfb581883a842a4e8ed0596462365f9397d285)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your C500 render node. The box coordinates are in source-image pixels. [C500 setup](../whitebox_cartoonizer/README.md)

Example inputs · [room.jpg](../../../models/finegrain_product_placement/room.jpg) · [product.png](../../../models/finegrain_product_placement/product.png)

```sh
bash tianyi/platforms/MUXI_C500/finegrain_product_placement/run.sh \
  --scene /workspace/tianyi/models/finegrain_product_placement/room.jpg \
  --reference /workspace/tianyi/models/finegrain_product_placement/product.png \
  --bbox 40 100 280 440 --seed 42 --output /outputs/placement.png
```

## Evaluation

The original ImgEdit Judge scored the 50 C500 outputs **0.868** and the A100 outputs **0.864**. [Finegrain evaluation and input credits](../../../../evaluation/finegrain_placement/README.md)

```sh
python3 -m evaluation.finegrain_placement.evaluate_MUXIC500 --model finegrain_product_placement
```
