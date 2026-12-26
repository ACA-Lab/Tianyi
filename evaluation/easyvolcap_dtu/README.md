# EasyVolcap on DTU scan 103

```bash
python -m evaluation.easyvolcap_dtu.evaluate
```

The fixture selects DTU views 15, 22 and 33 as sources and holds out view 23. It fetches the four rectified images and calibrated cameras from the pinned MVSNet DTU archive, and reads four depth members from the CasMVSNet ZIP to recreate valid-pixel masks. The rendering seed is 42 and the resolution ratio is 0.25 (128×160). [DTU archive](https://huggingface.co/datasets/saic3d/dtu_training/tree/333e084ff4deeedaf0638a2c7ba4519ba349610c) · [Official DTU preparation](https://github.com/zju3dv/EasyVolcap/blob/c8410c7d41b813a4fdc08fd38e47a4e5f4046656/docs/projects/enerf.md#dtu-dataset)

The archived single-view results were **PSNR 14.16767025 dB** and **SSIM 0.80516386**. The evaluator uses the renderer's float arrays rather than the saved PNG. Pass `--score-only` to reuse `generated/render_arrays.npz`.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 evaluator uses the same camera order, seed, image dimensions, and float-array scorer.

```sh
python3 -m evaluation.easyvolcap_dtu.evaluate_MUXIC500
```

Pass `--output-dir` to choose the output location. [EasyVolcap inference](../../tianyi/platforms/MUXI_C500/easyvolcap/README.md)
