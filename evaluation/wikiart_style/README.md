# WikiArt style validation

```bash
python -m evaluation.clean_fid.evaluate --model projected_gan_abstract_expressionism
python -m evaluation.clean_fid.evaluate --model projected_gan_popart
```

With the shared C500 image built and `MUXI_RENDER_DEVICE` set to the allocated render node:

```sh
python3 -m evaluation.wikiart_style.evaluate_MUXIC500 --model projected_gan_abstract_expressionism
python3 -m evaluation.wikiart_style.evaluate_MUXIC500 --model projected_gan_popart
```

The evaluation uses 100 generated paintings and a frozen 100-image subset of
the matching ArtGAN WikiArt validation style. The seed range is 42–141 for
generation. TorchMetrics computes FID and KID on 299 × 299 RGB bicubic images.
KID uses 100 subsets of 50 images. Both platforms score Pop Art on CPU and Abstract Expressionism on the accelerator. [Validation split and usage terms](https://github.com/cs-chan/ArtGAN/tree/27876da69ef538fd2bc90eb044e3231d4006f8e5/WikiArt%20Dataset)

The figures describe the selected validation subset. The checkpoint's exact
training membership is unpublished.
