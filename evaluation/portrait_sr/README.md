# 4× portrait super-resolution

```sh
python3 evaluation/portrait_sr/evaluate.py --model aura_sr_v2
```

The evaluator uses all 96 face-centered photographs in the Commons 2025 portrait set. Their recorded capture dates postdate the evaluated checkpoints. The model's evaluation config specifies the reference size. Pillow downsamples each RGB reference by 4× with bicubic interpolation. Seeds run from 42 through 137 in crop order. [Dataset and attribution](../commons_portraits/README.md)

PSNR compares the reconstructed and reference 8-bit RGB images over the entire frame. Each image contributes one value in dB with peak 255. The output directory contains the 96 reconstructed PNGs, individual MSE and PSNR scores, and the arithmetic mean of per-image PSNR.
