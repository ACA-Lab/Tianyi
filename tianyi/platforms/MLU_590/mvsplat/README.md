# MVSplat

[MVSplat](https://github.com/donydchen/mvsplat) builds a 3D Gaussian scene from
posed input images and renders new viewpoints. The MLU590 entry uses PyTorch
for Gaussian rasterization and downloads the RealEstate10K checkpoint from
Hugging Face.

## Inference

Run with a DTU dataset converted to the author's chunk format. Put the dataset
under the repository or the configured output directory so the container can
read it.

```bash
bash tianyi/platforms/MLU_590/mvsplat/run.sh --dataset /workspace/datasets/dtu --output-dir /outputs
```

## Evaluation

```bash
python3 evaluation/mvsplat_dtu/evaluate_MLU590.py --model mvsplat
```

The evaluator downloads the DTU data from Hugging Face and uses the same 25
views and PSNR/SSIM implementation as the A100 entry.
