# PiD on DIV2K

Evaluate DIV2K validation pairs 0801–0900 in filename order. The official bicubic 4× inputs use the same caption, `A detailed natural photograph.`, and seeds 42 through 141. PiD center-crops each input dimension down to a multiple of 16. Crop the HR target at four times the LR crop offsets. [Dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

Compute PSNR from 8-bit RGB MSE and SSIM using a uniform 7×7 window with sample covariance. Both metrics average the 100 image scores with equal weight. The output directory contains the input manifest, decoder PNGs, per-image scores and mean scores.

```sh
python3 evaluation/div2k_pid/evaluate.py --model pid_flux_2k
```

On C500, set `MUXI_RENDER_DEVICE` and run the evaluator with the shared C500 image. It downloads the same DIV2K validation pairs and calls the shared PiD inference and scoring code.

```sh
python3 -m evaluation.div2k_pid.evaluate_MUXIC500 --output-dir outputs/pid_flux_2k
```
