# DIV2K autoencoder reconstruction

```sh
python3 evaluation/div2k_vae/evaluate.py --model sdxl_vae_fp16_fix
```

The evaluation takes a centered 512 × 512 RGB crop from each DIV2K validation image, IDs 0801–0900. Each VAE encodes the crop and decodes the posterior mode in FP32. The evaluator saves all 100 reference and output pairs and computes full-frame PSNR after rounding to 8-bit RGB. [DIV2K validation data](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

For the SDXL checkpoints, Clean-FID 0.1.35 compares the reconstructions with the same reference crops using CPU Inception features, batch size 16. The companion polynomial KID uses 100 subsets and NumPy seed 0. Its estimate can be negative for these paired images. [Scoring implementation](../clean_fid/metrics.py)

The SD VAE FT-MSE run used CPU Inception features in batches of eight. Its paired polynomial KID excludes the matching reference and reconstruction from the cross term and uses all 100 pairs.

On MetaX C500, build the [shared image](../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.div2k_vae.evaluate_MUXIC500 --model sd_vae_ft_mse
python3 -m evaluation.div2k_vae.evaluate_MUXIC500 --model sdxl_vae_fp16_fix
python3 -m evaluation.div2k_vae.evaluate_MUXIC500 --model sdxl_vae
```
