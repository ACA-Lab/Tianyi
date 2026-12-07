# Set14 super-resolution

```sh
python3 evaluation/set14_sr/evaluate.py --model animesharp_x4
```

The evaluator downloads the 14 released HR files and the bicubic LR files for the checkpoint’s scale. Each pair is aligned at the top left. After trimming the right and bottom edges of the HR image to the reconstructed dimensions, scoring excludes a border of two or four HR pixels on every edge. [Set14 files and academic-use terms](https://huggingface.co/datasets/eugenesiow/Set14/tree/5afcf80d267dba61cdfa9a32b1a6fe4cca57b6d7)

The primary score is the mean per-image PSNR on BT.601 studio-range luminance with peak 255. The evaluator also writes SSIM on the same luminance pixels using an 11 × 11 Gaussian window (sigma 1.5), RGB PSNR, and all 14 output PNGs.

On MetaX C500, set `MUXI_RENDER_DEVICE` and run the same benchmark with the C500 inference module.

```sh
python3 -m evaluation.set14_sr.evaluate_MUXIC500 --model animesharp_v4_x2
python3 -m evaluation.set14_sr.evaluate_MUXIC500 --model animesharp_x4
```
