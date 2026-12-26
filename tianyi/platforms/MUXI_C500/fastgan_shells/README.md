# HugGAN FastGAN Few-Shot Shells on MetaX C500

This FastGAN generates 1024 × 1024 seashell images from 256-dimensional Gaussian noise. Both platforms load the published FP32 generator and draw one latent on the accelerator per seed. [Published checkpoint](https://huggingface.co/huggan/fastgan-few-shot-shells/tree/698843e8a0c88fb7384898ca5f09f82b55b26a93)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/fastgan_shells/run.sh --seed 42 --output-dir /outputs/shells
```

The [evaluation](../../../../evaluation/seashell_kid/README.md) compares 100 generated images with 12 credited iNaturalist photographs by full-sample polynomial KID. Both platforms extract Clean-FID Inception features on the CPU. The archived KID was 0.103650 on C500 and 0.105511 on A100.

```sh
python3 -m evaluation.seashell_kid.evaluate_MUXIC500
```
