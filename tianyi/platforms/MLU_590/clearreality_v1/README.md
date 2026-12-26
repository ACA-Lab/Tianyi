# ClearRealityV1 on MLU590

ClearRealityV1 is an ESRGAN upscaler for photographs. Spandrel loads the [4× checkpoint](https://huggingface.co/Kim2091/ClearRealityV1/tree/6bfd32e08342ad5d8ae5ac2fd6629a72d525c76e) for full-frame FP32 inference in the shared MLU590 image.

Example input · [portrait.jpg](../../../models/clearreality_v1/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/clearreality_v1/run.sh \
  --image /workspace/tianyi/models/clearreality_v1/portrait.jpg \
  --output /outputs/restored.png
```

```sh
python3 evaluation/commons_portraits/evaluate_MLU590.py --model clearreality_v1
```

Evaluation uses the same 96 Wikimedia Commons portrait crops as A100. It makes 128 × 128 bicubic inputs and scores the 512 × 512 outputs with RGB PSNR and SSIM. See [the evaluation protocol](../../../../evaluation/commons_portraits/README.md).
