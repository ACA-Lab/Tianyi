# COVID-19 lung CT synthetic 4× super-resolution

```sh
python3 evaluation/covid_ct_sr/evaluate.py --model medical_gensr_lidc_x4
```

The reference set contains 100 grayscale slices from the 2,308 original 220 × 220 JPEGs. In numeric order, sample `i` uses file `1 + i * 2307 // 99` for `i = 0…99`. Pillow downsamples each image to 55 × 55 with bicubic interpolation. The same interpolation produces the comparison baseline. The public record describes 44 patients. Its filenames identify images only, so the scores describe image-level reconstruction under synthetic degradation. [Dataset and CC BY 4.0 attribution](https://doi.org/10.5281/zenodo.20149264)

The evaluator removes four pixels on every edge before computing grayscale PSNR and SSIM. SSIM uses an 11 × 11 Gaussian window with σ = 1.5 and averages the valid interior. It writes one restored PNG per slice, the model and baseline metrics for each slice, and the arithmetic mean of each metric over all 100 slices.
