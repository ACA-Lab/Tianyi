# AnimeSharp V4 2× on MLU590

AnimeSharp V4 doubles the resolution of RGB illustrations. This runner uses the author's [Fast RCAN PixelUnshuffle checkpoint](https://huggingface.co/Kim2091/2x-AnimeSharpV4/tree/1a9339b5c308ab3990f6233be2c1169a75772878) with the same ComfyUI 512-pixel tiles and 32-pixel overlaps as the A100 runner.

Example input · [bench-128.png](../../../models/animesharp_v4_x2/bench-128.png)

```sh
bash tianyi/platforms/MLU_590/animesharp_v4_x2/run.sh \
  --image /workspace/tianyi/models/animesharp_v4_x2/bench-128.png \
  --output /outputs/restored.png
```

```sh
python3 evaluation/set14_sr/evaluate_MLU590.py --model animesharp_v4_x2
```

The benchmark uses 14 Set14 bicubic pairs and reports luma PSNR and SSIM and RGB PSNR. [Dataset and scoring](../../../../evaluation/set14_sr/README.md)
