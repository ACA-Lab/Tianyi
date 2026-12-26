# UltraSharpV2 on MLU590

UltraSharpV2 is a DAT upscaler for RGB images. Spandrel loads the [4× checkpoint](https://huggingface.co/Kim2091/UltraSharpV2/tree/2d1db39ff692c111da92112d49f833e4ad7035ae) for full-frame FP32 inference in the shared MLU590 image.

Example input · [portrait.jpg](../../../models/ultrasharp_v2/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/ultrasharp_v2/run.sh \
  --image /workspace/tianyi/models/ultrasharp_v2/portrait.jpg \
  --output /outputs/restored.png
```

```sh
python3 evaluation/commons_portraits/evaluate_MLU590.py --model ultrasharp_v2
```

Evaluation uses the same 96 Wikimedia Commons portrait crops as A100. It makes 128 × 128 bicubic inputs and scores the 512 × 512 outputs with RGB PSNR and SSIM. See [the evaluation protocol](../../../../evaluation/commons_portraits/README.md).
