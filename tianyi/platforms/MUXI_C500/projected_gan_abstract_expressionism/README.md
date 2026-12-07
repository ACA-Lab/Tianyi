# Projected GAN Abstract Expressionism on MetaX C500

The [HugGAN checkpoint](https://huggingface.co/huggan/projected_gan_abstract_expressionism) generates 256 × 256 abstract paintings. Both platforms use the authors’ FP32 generator with one 256-dimensional Gaussian latent per seed.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/projected_gan_abstract_expressionism/run.sh --seed 42 --output-dir /outputs/projected_gan_abstract_expressionism
```

The [WikiArt evaluation](../../../../evaluation/wikiart_style/README.md) compares 100 outputs against 100 paintings from the Abstract Expressionism validation split. The archived FID was 234.2623 on C500 and 234.2818 on A100.

```sh
python3 -m evaluation.wikiart_style.evaluate_MUXIC500 --model projected_gan_abstract_expressionism
```
