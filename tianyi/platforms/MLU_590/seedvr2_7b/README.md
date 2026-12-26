# SeedVR2 7B on MLU590

SeedVR2 7B restores RGB video at 4× resolution. The standard checkpoint runs a single BF16 diffusion step at guidance 1 over overlapping five-frame windows. [Model weights](https://huggingface.co/ByteDance-Seed/SeedVR2-7B/tree/eb0c4281d41ba3767d4f14370f0e37e9e9180c16)

Example input · [road-frames](../../../models/seedvr2_7b/road-frames/)

```sh
bash tianyi/platforms/MLU_590/seedvr2_7b/run.sh \
  --frames /workspace/tianyi/models/seedvr2_7b/road-frames \
  --output-dir /outputs/restored
```

The evaluator downloads all 100 REDS validation frames from sequence 027 and scores the standard checkpoint with RGB PSNR and SSIM. The evaluation follows the A100 window order and seeds 42–66. [Evaluation protocol](../../../../evaluation/reds_seedvr/README.md)

```sh
python3 evaluation/reds_seedvr/evaluate_MLU590.py --model seedvr2_7b
```
