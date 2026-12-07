# MVSplat DTU evaluation

```bash
bash scripts/run_a100.sh a100-cu124-mvsplat python -m evaluation.mvsplat_dtu.evaluate \
    --output-dir /outputs/mvsplat_dtu
```

The 25 fixed targets cover 16 held-out DTU scenes from the ENeRF validation split. The evaluator downloads the pinned DTU training archive (20.4 GB), extracts the selected images and cameras, and uses the MVSplat two-context index. The frozen fixture fills unavailable views with black images and the target camera, This affects at least one context view in 17 of the 25 cases. [DTU archive](https://huggingface.co/datasets/saic3d/dtu_training/tree/333e084ff4deeedaf0638a2c7ba4519ba349610c) · [View index](https://github.com/donydchen/mvsplat/blob/01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01/assets/evaluation_index_dtu_nctx2.json) · [Frozen fixture](protocol.json)

The evaluator compares RGB predictions with the original target at 256 × 256 and averages per-view PSNR and SSIM. The archived result is **11.002129497528076 dB** PSNR and **0.39980988144874574** SSIM. It reports a subset score. Use `--predictions` to score saved views.

## MetaX C500

Build the shared image and select the render node. C500 uses the same 25 targets, camera indices, checkpoint, 256 × 256 resolution, and PSNR and SSIM calculations as A100. The accepted run reported **11.048954 dB** PSNR and **0.392536** SSIM. Metrics are written to `outputs/mvsplat_dtu/metrics.json`. [C500 setup](../../tianyi/platforms/MUXI_C500/mvsplat/README.md)

```bash
python3 -m evaluation.mvsplat_dtu.evaluate_MUXIC500 --model mvsplat
```
