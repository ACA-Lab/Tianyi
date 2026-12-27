# Luma IMM on ImageNetV2

The evaluator selects one image from each of 100 fixed classes in the ImageNetV2 matched-frequency test split. It generates the matching class labels in batches of four with seeds 42–141. KID uses 2,048-dimensional Inception features and 100 subsets of 50 images, with seed 42. FID uses the same features and is a secondary measure. [ImageNetV2 dataset](https://github.com/modestyachts/ImageNetV2)

```sh
bash scripts/run_a100.sh a100-cu124-imm python -m evaluation.imm_imagenetv2.evaluate \
  --output-dir /outputs/imm_imagenetv2
```

On MetaX C500, use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.imm_imagenetv2.evaluate_MUXIC500
```

On Ascend 910B, run the same split with CPU scoring.

```sh
bash tianyi/platforms/Ascend_910B/luma_imm/run.sh --evaluate --output-dir /outputs/imm
```
