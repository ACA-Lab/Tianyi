# AnimeSharp 4× on MLU590

AnimeSharp is an ESRGAN model for upscaling illustrations. The runner uses the author's [4× checkpoint](https://huggingface.co/Kim2091/AnimeSharp/tree/7696d95ced82b0c1f2a41f6ac73336133f0a90e1) in FP32.

Example input · [bench-128.png](../../../models/animesharp_x4/bench-128.png)

```sh
bash tianyi/platforms/MLU_590/animesharp_x4/run.sh \
  --image /workspace/tianyi/models/animesharp_x4/bench-128.png \
  --output /outputs/restored.png
```

```sh
python3 evaluation/set14_sr/evaluate_MLU590.py --model animesharp_x4
```

The benchmark uses the 14 released Set14 bicubic pairs and reports luma PSNR and SSIM and RGB PSNR. [Dataset and scoring](../../../../evaluation/set14_sr/README.md)
