# NV-Generate-MR

Generate a synthetic T1-weighted MRI volume on one CUDA 12.4 A100 with the [NVIDIA MAISI sampler](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR). The [NVIDIA checkpoint and VAE](https://huggingface.co/nvidia/NV-Generate-MR) download from Hugging Face under the NVIDIA OneWay Non-Commercial License for academic research. The author configuration uses 30 steps and guidance scale 15 to generate a 128 × 256 × 256 NIfTI volume at 1.25 × 1 × 1 mm spacing.

```bash
tianyi/models/nv_generate_mr/run.sh --output-dir /outputs/nv_generate_mr
```

```bash
GPU_ID=0,1,2,3,4,5 python3 -m evaluation.ixi_fid.evaluate --model nv_generate_mr
```

The evaluation generates 100 volumes with seeds 42–141 and compares them with 100 fixed T1 volumes from [IXI](https://brain-development.org/ixi-dataset/). After RAS orientation, resampling and cropping or padding, the scorer computes RadImageNet FID on the central 40% of slices in each plane. The archived XY, YZ and ZX scores were **7.60643**, **24.73710** and **12.56161**, with a mean of **14.96838**. Use `--score-only` for saved volumes. This is a cross-cohort distribution comparison.

IXI Dataset by the Biomedical Image Analysis Group at Imperial College London, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
