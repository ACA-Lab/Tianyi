# pixelSplat on MLU590

pixelSplat reconstructs a 3D Gaussian scene from two posed images and renders
new views. MLU590 uses the same RealEstate10K checkpoint and camera settings
as A100. Gaussian rasterization runs on MLU through the shared PyTorch renderer.
[Author source](https://github.com/dcharatan/pixelsplat/tree/2331f53458b8efa3975ec3cf1c2e54a6c69b5c9c) · [Checkpoint](https://huggingface.co/dylanebert/pixelSplat/blob/f66c00e4f43b7347f61eee8801f19c5a09405d10/re10k.ckpt)

## Inference

Place the author's chunked dataset under the output mount. The launcher
downloads the checkpoint and uses the author's evaluation index by default.

```sh
bash tianyi/platforms/MLU_590/pixelsplat/run.sh --dataset /outputs/re10k_subset --output-dir /outputs/rendered
```

Pass `--index` to supply a different context and target view index.

## Evaluation

```sh
python3 evaluation/re10k_subset/evaluate_MLU590.py --model pixelsplat
```

The evaluator downloads the author's subset and computes PSNR and SSIM over
114 target views from 38 scenes. Results are written under
`outputs/pixelsplat-re10k-mlu590/`. [Dataset](../../../../evaluation/re10k_subset/README.md)
