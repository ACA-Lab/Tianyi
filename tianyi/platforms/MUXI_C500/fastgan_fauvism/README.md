# HugGAN FastGAN Fauvist Still Life on MetaX C500

This FastGAN generates 1024 × 1024 Fauvist still lifes. Both platforms use the published FP32 generator and draw a 256-dimensional Gaussian latent on the accelerator for each seed. [Published checkpoint](https://huggingface.co/huggan/fastgan-few-shot-fauvism-still-life/tree/502ee8340517914274b3defaf5dfe3a29240c71f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/fastgan_fauvism/run.sh --seed 42 --output-dir /outputs/fauvism
```

The [evaluation](../../../../evaluation/fauvism_kid/README.md) compares 100 generated images with 11 public artworks using polynomial KID. Both launchers score on the CPU with the same Inception weights and 2,000 bootstrap resamples.

```sh
python3 -m evaluation.fauvism_kid.evaluate_MUXIC500
```
