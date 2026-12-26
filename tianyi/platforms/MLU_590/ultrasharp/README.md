# UltraSharp on MLU590

UltraSharp is an ESRGAN upscaler for RGB images. Spandrel loads the [4× checkpoint](https://huggingface.co/Kim2091/UltraSharp/tree/920fe218c211f831b43cb30327f203e2b59f5dab) for full-frame FP32 inference in the shared MLU590 image.

Example input · [portrait.jpg](../../../models/ultrasharp/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/ultrasharp/run.sh \
  --image /workspace/tianyi/models/ultrasharp/portrait.jpg \
  --output /outputs/restored.png
```

```sh
python3 evaluation/commons_portraits/evaluate_MLU590.py --model ultrasharp
```

The evaluation recreates the 128 × 128 bicubic inputs from 96 Wikimedia Commons portrait crops and reports mean RGB PSNR and SSIM. See [the evaluation protocol](../../../../evaluation/commons_portraits/README.md).
