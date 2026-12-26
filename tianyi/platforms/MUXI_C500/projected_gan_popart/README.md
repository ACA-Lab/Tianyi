# Projected GAN Pop Art on MetaX C500

This [HugGAN checkpoint](https://huggingface.co/huggan/projected_gan_popart) generates 256 × 256 Pop Art paintings. The two inference launchers use the authors’ FP32 generator and the same seeded 256-dimensional Gaussian latents.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/projected_gan_popart/run.sh --seed 42 --output-dir /outputs/projected_gan_popart
```

The [WikiArt evaluation](../../../../evaluation/wikiart_style/README.md) compares 100 generated images with 100 paintings from the Pop Art validation split. CPU scoring of the archived outputs gave FID 198.6700 for C500 and 198.7568 for A100.

```sh
python3 -m evaluation.wikiart_style.evaluate_MUXIC500 --model projected_gan_popart
```
