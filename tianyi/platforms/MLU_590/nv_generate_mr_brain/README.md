# NV-Generate-MR-Brain

Generate T1-weighted synthetic brain MRI on one MLU590 using the [NVIDIA MAISI sampler](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR). The [denoiser](https://huggingface.co/nvidia/NV-Generate-MR-Brain) and [shared VAE](https://huggingface.co/nvidia/NV-Generate-CT) download from Hugging Face. The release configuration produces a 256 × 256 × 128 NIfTI volume at 0.94 × 0.94 × 1.36 mm spacing in 30 steps with guidance scale 2.

```bash
tianyi/platforms/MLU_590/nv_generate_mr_brain/run.sh --output-dir /outputs/nv_generate_mr_brain
```

```bash
python3 evaluation/ixi_fid/evaluate_MLU590.py --model nv_generate_mr_brain
```

The evaluation generates 100 volumes with seeds 42–141 and compares them with 100 fixed T1 volumes from [IXI](https://brain-development.org/ixi-dataset/). The scorer reorients volumes to RAS, resamples to 0.94 × 0.94 × 1.36 mm, pads or crops to 256 × 256 × 128, and computes RadImageNet FID on the central 40% of slices in each plane. The archived MLU590 scores were **14.55043** (XY), **22.82757** (YZ) and **23.13974** (ZX), with a mean of **20.17258**. Use `--score-only` to evaluate saved volumes. This is a cross-cohort distribution comparison.

IXI Dataset by the Biomedical Image Analysis Group at Imperial College London, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
