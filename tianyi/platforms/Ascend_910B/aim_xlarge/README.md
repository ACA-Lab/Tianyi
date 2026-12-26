# AiM XL on Ascend 910B

Generate a 256 × 256 image with the [AiM checkpoint](https://huggingface.co/hp-l33/aim-xlarge). The seed determines both the ImageNet class and the token draws.

```bash
bash tianyi/platforms/Ascend_910B/aim_xlarge/run.sh --seed 42 --output-dir /outputs/aim_xlarge
```

Generate four batches of 25 images on one NPU and compute [ImageNetV2 KID](../../../../evaluation/imagenetv2_kid/) on CPU.

```bash
python3 -m evaluation.imagenetv2_kid.evaluate_ascend910b --model aim_xlarge
```
