# ImageNetV2 matched-frequency KID

```sh
python3 evaluation/imagenetv2_kid/evaluate.py --model aim_base --gpus 0 1 2 3
```

Four independent A100 workers generate 25 images each, covering seeds 42–141. For each seed, AiM first draws one ImageNet class on the GPU and then samples image tokens from the same random stream. Each shard records the class and output for every seed.

The reference is the complete matched-frequency ImageNetV2 split, with ten photographs for each of 1,000 classes. Clean-FID 0.1.35 extracts 2,048-dimensional Inception features in batches of 32 on one GPU and saves both feature matrices. Polynomial KID uses 100 subsets of 100 images per side and NumPy seed 0, drawing generated rows first. The 100 generated samples cover only a subset of the classes. [ImageNetV2](https://github.com/modestyachts/ImageNetV2) · [Frozen archive](https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/d626240be2538720e83103a0e1178d24aca8b12c) · [Clean-FID](https://github.com/GaParmar/clean-fid)

## Cambricon MLU590

Save the A100 `reference_inception_features.npy` as
`outputs/aim_base/imagenetv2_kid_mlu590/imagenetv2_reference.npy`.
Use the corresponding output directory for `aim_large` and `aim_xlarge`.

```sh
python3 -m evaluation.imagenetv2_kid.evaluate_MLU590 --model aim_base
```

## MetaX C500

Copy `outputs/aim_base/imagenetv2_kid/reference_inception_features.npy`
from the A100 run above. All three checkpoints use the same 10,000
ImageNetV2 reference features. Place the file beside the
[AiM rounding tables](../../tianyi/platforms/MUXI_C500/aim_base/README.md)
in `outputs/` on the C500 host. Set `MUXI_RENDER_DEVICE` to the assigned
render node.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.imagenetv2_kid.evaluate_MUXIC500 --model aim_base
python3 -m evaluation.imagenetv2_kid.evaluate_MUXIC500 --model aim_large
python3 -m evaluation.imagenetv2_kid.evaluate_MUXIC500 --model aim_xlarge
```

One C500 generates seeds 42–141. Clean-FID 0.1.35 extracts features on
the CPU in batches of 32. Both platforms set the KID subset limit to 1,000.
With 100 generated images, each of the 100 draws uses all 100 generated
images and 100 reference images. Use `--score-only` to score existing PNGs.

| Model | A100 KID | C500 KID |
| --- | ---: | ---: |
| [AiM Base](../../tianyi/platforms/MUXI_C500/aim_base/README.md) | 0.02777827 | 0.02810222 |
| [AiM Large](../../tianyi/platforms/MUXI_C500/aim_large/README.md) | 0.01791565 | 0.01747559 |
| [AiM XL](../../tianyi/platforms/MUXI_C500/aim_xlarge/README.md) | 0.01215560 | 0.01199788 |
