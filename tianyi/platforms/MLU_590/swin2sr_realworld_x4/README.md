# Swin2SR Real-World 4× on MLU590

Swin2SR restores low-resolution RGB images at four times their original size. This checkpoint was trained with BSRGAN degradations and runs in FP32 on MLU590. The shared image downloads the [same checkpoint as A100](https://huggingface.co/caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr/tree/bb13f02e45e88d00b6c202b3fbe6a181af144606).

Example input · [bench-128.png](../../../models/swin2sr_realworld_x4/bench-128.png)

```sh
bash tianyi/platforms/MLU_590/swin2sr_realworld_x4/run.sh \
  --image /workspace/tianyi/models/swin2sr_realworld_x4/bench-128.png \
  --output /outputs/restored.png
```

```sh
python3 evaluation/div2k_sr/evaluate_MLU590.py --model swin2sr_realworld_x4
```

The evaluator uses the official bicubic 4× inputs and corresponding high-resolution images from the DIV2K validation split. It writes RGB PSNR and SSIM for all 100 images. See [DIV2K evaluation](../../../../evaluation/div2k_sr/README.md).
