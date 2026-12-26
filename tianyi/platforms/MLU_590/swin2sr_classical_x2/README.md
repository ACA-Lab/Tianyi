# Swin2SR Classical 2× on MLU590

Swin2SR restores a low-resolution RGB image at twice its original size. The MLU590 launcher uses the same FP32 checkpoint and Transformers image processor as A100. The shared MLU590 image downloads the [checkpoint](https://huggingface.co/caidas/swin2SR-classical-sr-x2-64/tree/cee1c923c6a37361c6e5650b65dcf4be821e5d52) on first use.

Example input · [bench-128.png](../../../models/swin2sr_classical_x2/bench-128.png)

```sh
bash tianyi/platforms/MLU_590/swin2sr_classical_x2/run.sh \
  --image /workspace/tianyi/models/swin2sr_classical_x2/bench-128.png \
  --output /outputs/restored.png
```

```sh
python3 evaluation/div2k_sr/evaluate_MLU590.py --model swin2sr_classical_x2
```

The evaluator downloads the 100 DIV2K validation images, creates the low-resolution inputs with Pillow bicubic resizing and writes mean RGB PSNR and SSIM to `metrics.json`. See [DIV2K evaluation](../../../../evaluation/div2k_sr/README.md).
