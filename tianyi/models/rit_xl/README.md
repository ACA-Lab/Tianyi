# RiT-XL/16

RiT samples an ImageNet class in DINOv2-S feature space and decodes it to a 256 × 256 RGB image. The recorded run used the first EMA checkpoint, 25 FP32 Heun steps, coupled noise and CFG 3.7 between times 0.1 and 0.98. [RiT implementation](https://github.com/lezhang7/RiT/tree/08a2022adeb5784d9cddd6a8be807eb3b2b556c7) · [Checkpoint](https://huggingface.co/le723z/RiT/tree/3910531868ceafb86091f506a78f0e99a7ccfff6)

```sh
bash tianyi/models/rit_xl/run.sh --class-labels 207 --seed 42 --output-dir /outputs/rit
python3 evaluation/imagenet_class_fid/evaluate.py --model rit_xl
```

One A100 generated 100 images across 100 classes. Against the matching ImageNet validation subset, Clean-FID measured **163.877208** FID and **0.00502562** KID. [Evaluation](../../../evaluation/imagenet_class_fid/README.md)
