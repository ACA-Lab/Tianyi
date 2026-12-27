# RiT-XL/16 on Ascend 910B

Generate a 256 × 256 image in 25 Heun steps. The runner downloads [RiT](https://huggingface.co/le723z/RiT), [DINOv2-S](https://huggingface.co/facebook/dinov2-with-registers-small) and the [RAE decoder](https://huggingface.co/nyu-visionx/RAE-collections).

```sh
bash tianyi/platforms/Ascend_910B/rit_xl/run.sh --class-labels 207 --seed 42 --output-dir /outputs/rit
```

Compare 100 generated images with the [ImageNet validation subset](../../../../evaluation/imagenet_class_fid/) using Clean-FID and KID.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_ascend910b --model rit_xl
```
