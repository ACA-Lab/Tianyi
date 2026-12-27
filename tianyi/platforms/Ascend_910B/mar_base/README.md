# MAR-Base on Ascend 910B

The first run downloads [MAR-Base and KL-16](https://huggingface.co/jadechoghari/mar).

```bash
bash tianyi/platforms/Ascend_910B/mar_base/run.sh --class-labels 207 --output-dir /outputs/mar_base
```

Compute FID and KID for 100 classes from [ImageNet validation](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256).

```bash
python -m evaluation.imagenet_class_fid.evaluate_ascend910b --model mar_base
```
