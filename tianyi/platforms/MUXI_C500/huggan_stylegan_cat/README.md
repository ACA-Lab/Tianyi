# HugGAN StyleGAN Cat on MetaX C500

The [HugGAN checkpoint](https://huggingface.co/huggan/stylegan_cat256) generates 256 × 256 cat portraits from Gaussian noise. C500 uses the same GenForce generator and weights as A100, with FP32, truncation psi 0.7 for the first eight layers, and randomized noise disabled.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/huggan_stylegan_cat/run.sh --seed 42 --output-dir /outputs/huggan_stylegan_cat
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) uses 100 generated images from seeds 42–141 and 300 original [iNaturalist photographs](../../../../evaluation/clean_fid/inaturalist_cats.csv). The archived FID was 186.2991 on C500 and 186.2161 on A100.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model huggan_stylegan_cat
```
