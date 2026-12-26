# 4xRealWebPhoto v4 DAT2 on MLU590

RealWebPhoto DAT2 is a dual aggregation transformer for 4× photo restoration. The MLU runner loads the official PyTorch weights in FP32 through Spandrel. These weights correspond to the same DAT2 model as the ONNX graph used on A100. [Checkpoint](https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2/tree/95e9cd50553951c27d86bafbdc1bc27ca8e750d2)

## Inference

The first run downloads the safetensors checkpoint from Hugging Face.

Example input · [bench-128.png](../../../models/realwebphoto_dat2_x4/bench-128.png)

```sh
bash tianyi/platforms/MLU_590/realwebphoto_dat2_x4/run.sh \
  --image /workspace/tianyi/models/realwebphoto_dat2_x4/bench-128.png \
  --output /outputs/realwebphoto_dat2_x4/restored.png
```

## Evaluation

The evaluator restores 100 DIV2K validation crops from 64 × 64 bicubic inputs and compares the outputs with their 256 × 256 references. The archived MLU590 run averaged **25.240377 dB** RGB PSNR and **0.715987** SSIM. The scorer also reports paired KID. [DIV2K protocol](../../../../evaluation/div2k_dat/README.md)

```sh
python3 evaluation/div2k_dat/evaluate_MLU590.py --model realwebphoto_dat2_x4
```

References, reconstructions, per-image scores and `metrics.json` go to `outputs/realwebphoto_dat2_x4/div2k_dat-mlu590/`.
