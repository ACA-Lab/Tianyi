# R3GAN ImageNet 64 on MetaX C500

The [class-conditioned R3GAN checkpoint](https://huggingface.co/brownvc/R3GAN-ImgNet-64x64) generates 64 × 64 ImageNet images from Gaussian noise. Both launchers use FP32, the same NumPy seed schedule and the reference activation and resampling operators. The default class is 207, golden retriever.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/r3gan_imagenet64/run.sh --seed 42 --class-index 207 --output-dir /outputs/r3gan_imagenet64
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 outputs with all 50 class-207 images in the pinned [64-pixel ImageNet validation split](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-64x64/tree/f12246fedf1127d5b34bea760b61ef00e0f3d603). The archived FID was 131.3511 on C500 and 131.2881 on A100.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model r3gan_imagenet64
```
