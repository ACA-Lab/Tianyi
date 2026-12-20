# RiT-XL/16 on MetaX C500

RiT generates DINOv2 features for an ImageNet class and decodes them
into a 256 × 256 RGB image. The [A100 sampler](../../../models/rit_xl/infer.py)
uses the first EMA weights, 25 FP32 Heun steps, coupled noise and CFG 3.7
between times 0.1 and 0.98.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the [RiT checkpoint](https://huggingface.co/le723z/RiT),
[DINOv2 encoder](https://huggingface.co/facebook/dinov2-with-registers-small)
and [RAE decoder](https://huggingface.co/nyu-visionx/RAE-collections).

```sh
bash tianyi/platforms/MUXI_C500/rit_xl/run.sh \
  --class-labels 207 --seed 42 --output-dir /outputs/rit
```

[ImageNet class-conditioned FID](../../../../evaluation/imagenet_class_fid/README.md)
uses 100 labels and seeds 42–141. The evaluator generates one image per
label and computes FID and KID on CPU against the matching validation images.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model rit_xl
```
