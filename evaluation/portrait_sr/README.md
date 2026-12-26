# 4× portrait super-resolution

```sh
python3 evaluation/portrait_sr/evaluate.py --model aura_sr_v2
```

The evaluator uses all 96 face-centered photographs in the Commons 2025 portrait set. Their recorded capture dates postdate the evaluated checkpoints. The model's evaluation config specifies the reference size. Pillow downsamples each RGB reference by 4× with bicubic interpolation. Seeds run from 42 through 137 in crop order. [Dataset and attribution](../commons_portraits/README.md)

PSNR compares the reconstructed and reference 8-bit RGB images over the entire frame. Each image contributes one value in dB with peak 255. The output directory contains the 96 reconstructed PNGs, individual MSE and PSNR scores, and the arithmetic mean of per-image PSNR.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 launcher runs the same portrait loader and PSNR scorer as A100. [AuraSR v2 inference](../../tianyi/platforms/MUXI_C500/aura_sr_v2/README.md)

```sh
python3 -m evaluation.portrait_sr.evaluate_MUXIC500 --model aura_sr_v2
```

DeepFloyd IF-II-M and IF-II-L use 256 × 256 reference crops and the same portrait prompt for all 96 images. [DeepFloyd IF-II-L inference](../../tianyi/platforms/MUXI_C500/deepfloyd_if_ii_l_v1/README.md) · [DeepFloyd IF-II-M inference](../../tianyi/platforms/MUXI_C500/deepfloyd_if_ii_m_v1/README.md)

```sh
python3 -m evaluation.portrait_sr.evaluate_MUXIC500 --model deepfloyd_if_ii_l_v1
python3 -m evaluation.portrait_sr.evaluate_MUXIC500 --model deepfloyd_if_ii_m_v1
```

### StableSR Turbo

[StableSR Turbo](../../tianyi/platforms/MUXI_C500/stablesr_turbo/) restores 128 × 128 inputs to 512 × 512 with four DDPM steps, a decoder weight of 0.5 and wavelet color correction. Both platforms use the same 96 Commons crops and reset the seed to 42 plus the crop index before encoding each image.

On A100, use the portrait reference command below. It applies the per-image seed schedule inside the container and saves results in `outputs/stablesr_turbo/portrait-sr-a100/`. The [ImgEdit evaluation](../../tianyi/models/stablesr_turbo/README.md) uses a different dataset and metric.

```sh
bash evaluation/portrait_sr/stablesr_reference.sh
```

On C500, run the same portrait benchmark with the shared image.

```sh
python3 -m evaluation.portrait_sr.evaluate_MUXIC500 --model stablesr_turbo
```

The primary metric is mean RGB PSNR over 96 pairs. The A100 run scored **25.9047 dB** and the C500 run scored **24.8505 dB**, a relative difference of **4.07%**. Auxiliary RGB SSIM with a 7 × 7 window was **0.77926** and **0.71812**, respectively, a **7.85%** difference. See `outputs/stablesr_turbo/portrait-sr-muxic500/` for the restored images, per-image scores and summary.
