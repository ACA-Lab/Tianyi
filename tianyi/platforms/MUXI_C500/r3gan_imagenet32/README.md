# R3GAN ImageNet 32 on MetaX C500

The [R3GAN checkpoint](https://huggingface.co/brownvc/R3GAN-ImgNet-32x32) generates 32 × 32 ImageNet images conditioned on a class index. The C500 launcher shares A100’s FP32 generation code and reference operators. The default class is 207, golden retriever.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/r3gan_imagenet32/run.sh --seed 42 --class-index 207 --output-dir /outputs/r3gan_imagenet32
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 seeded outputs with all 50 class-207 images in the pinned [32-pixel ImageNet validation split](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-32x32/tree/1932ab041d31b7853f4b00033635c9220be5f622). Both platforms score on CPU with batches of eight. The archived FID was 198.0507 on C500 and 198.3852 on A100.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model r3gan_imagenet32
```
