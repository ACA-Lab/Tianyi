# 4xNomos8kDAT on MLU590

Nomos8k DAT is a dual aggregation transformer trained for 4× photo restoration. The runner loads Phips's Nomos8k checkpoint through Spandrel and restores images in FP32. [Checkpoint](https://huggingface.co/Phips/4xNomos8kDAT/tree/b727ff61e956d7c170b0a00f6c5f86efb75ea190)

## Inference

Put the input image in `outputs/` and run from the repository root with the shared MLU590 image. The weights download from Hugging Face on the first run.

```sh
bash tianyi/platforms/MLU_590/nomos8k_dat_x4/run.sh \
  --image /outputs/input.png --output /outputs/nomos8k_dat_x4/restored.png
```

## Evaluation

The evaluator downloads DIV2K validation images and restores 100 center crops from 64 × 64 bicubic inputs. The archived MLU590 run averaged **25.034209 dB** RGB PSNR and **0.685760** SSIM. The scorer also reports paired KID. [DIV2K protocol](../../../../evaluation/div2k_dat/README.md)

```sh
python3 evaluation/div2k_dat/evaluate_MLU590.py --model nomos8k_dat_x4
```

References, reconstructions, per-image scores and `metrics.json` go to `outputs/nomos8k_dat_x4/div2k_dat-mlu590/`.
