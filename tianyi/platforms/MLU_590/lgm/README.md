# LGM on MLU590

LGM reconstructs a Gaussian splat from four RGB images and their camera poses. The runner downloads the [fixed-rotation FP16 checkpoint](https://huggingface.co/ashawkey/LGM/tree/bc0097d24ffc5efc2e6a216edd579128f85f53ab). Give each image a matching 4×4 IBRNet camera pose and put both under `outputs/`.

```sh
bash tianyi/platforms/MLU_590/lgm/run.sh \
  --images /outputs/view_{00,01,02,03}.png \
  --poses /outputs/pose_{00,01,02,03}.txt \
  --output /outputs/scene.ply
```

```sh
python3 evaluation/gso_lgm/evaluate_MLU590.py --model lgm
```

The evaluation downloads the IBRNet Google Scanned Objects renderings and uses the same 30 cases as A100. The network runs in FP16 on MLU590. The held-out camera is rasterized in FP32 on CPU for foreground PSNR. [Dataset and metric](../../../../evaluation/gso_lgm/README.md)
