# Swin2SR Lightweight 2× on MLU590

This compact Swin2SR model doubles the resolution of an RGB image. It uses the published [Lightweight 2× checkpoint](https://huggingface.co/caidas/swin2SR-lightweight-x2-64/tree/07e8e61492ce6daf4f34c651622960faf110c17f) in FP32.

Example input · [bench-128.png](../../../models/swin2sr_lightweight_x2/bench-128.png)

```sh
bash tianyi/platforms/MLU_590/swin2sr_lightweight_x2/run.sh \
  --image /workspace/tianyi/models/swin2sr_lightweight_x2/bench-128.png \
  --output /outputs/restored.png
```

```sh
python3 evaluation/div2k_sr/evaluate_MLU590.py --model swin2sr_lightweight_x2
```

The benchmark uses the 100 DIV2K validation images and constructs the inputs by bicubic downsampling. PSNR and SSIM are computed on RGB with a two-pixel border removed. [DIV2K evaluation](../../../../evaluation/div2k_sr/README.md)
