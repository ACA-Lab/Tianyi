# DiP ImageNet on Ascend 910B

The runner downloads the [DiP EMA checkpoint](https://huggingface.co/zhen-nan/DiP) and samples a 256 × 256 image for each class label in 100 Euler steps.

```bash
bash tianyi/platforms/Ascend_910B/dip_imagenet/run.sh --class-labels 0 10 20 --seed 42 --output-dir /outputs/dip
```

Measure FID and KID on 100 classes against [ImageNet validation images](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256).

```bash
python3 -m evaluation.imagenet_class_fid.evaluate_ascend910b --model dip_imagenet
```
