# Arm Neural Super Sampling on Ascend 910B

Place the ordered capture files under `inputs/nss/test`. Inference downloads the
[FP32 high-quality checkpoint](https://huggingface.co/Arm/neural-super-sampling)
and reconstructs each frame at 2× resolution.

```bash
bash tianyi/platforms/Ascend_910B/arm_nss/run.sh --test-dir inputs/nss/test
```

The evaluator downloads the [100-frame Bistro sequence](https://huggingface.co/datasets/Arm/neural-graphics-dataset)
and measures PSNR, SSIM and temporal PSNR before PNG conversion.

```bash
python3 evaluation/arm_nss/evaluate_ascend910b.py
```
