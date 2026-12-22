# SiT-XL/2 Internal Guidance on MetaX C500

SiT-XL/2 generates a 256 × 256 image from an ImageNet class label. It uses the same EMA checkpoint, EMA VAE and FP32 sampling as A100, with 250 Euler–Maruyama steps, CFG 1.35 and internal guidance 1.4. [Author code](https://github.com/CVL-UESTC/Internal-Guidance) · [Weights](https://huggingface.co/CVLUESTC/Internal-Guidance/tree/c4b765448bdd1086cc417ce481eef893cc0b638a/SiT) · [EMA VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/sit_xl_internal_guidance/run.sh \
  --class-labels 0 10 20 --seed 42 --output-dir /outputs/sit_xl_internal_guidance
```

The [ImageNet evaluation](../../../../evaluation/imagenet_class_fid/README.md) compares samples from 100 classes with the corresponding validation photographs using Clean-FID and KID.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model sit_xl_internal_guidance
```
