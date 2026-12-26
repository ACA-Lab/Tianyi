# NV-Generate-MR

Generate a synthetic T1-weighted MRI volume on one MLU590 with the [NVIDIA MAISI sampler](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR). The [NVIDIA checkpoint and VAE](https://huggingface.co/nvidia/NV-Generate-MR) download from Hugging Face under the NVIDIA OneWay Non-Commercial License for academic research. The author configuration uses 30 steps and guidance scale 15 to generate a 128 × 256 × 256 NIfTI volume at 1.25 × 1 × 1 mm spacing.

```bash
tianyi/platforms/MLU_590/nv_generate_mr/run.sh --output-dir /outputs/nv_generate_mr
```

```bash
python3 evaluation/ixi_fid/evaluate_MLU590.py --model nv_generate_mr
```

The evaluation generates 100 volumes with seeds 42–141 and compares them with 100 fixed T1 volumes from [IXI](https://brain-development.org/ixi-dataset/). After RAS orientation, resampling and cropping or padding, the scorer computes RadImageNet FID on the central 40% of slices in each plane. The archived MLU590 scores were **7.66756** (XY), **25.22217** (YZ) and **12.65800** (ZX), with a mean of **15.18258**. Use `--score-only` for saved volumes. This is a cross-cohort distribution comparison.

IXI Dataset by the Biomedical Image Analysis Group at Imperial College London, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
