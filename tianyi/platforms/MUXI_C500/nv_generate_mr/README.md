# NV-Generate-MR on MetaX C500

NV-Generate-MR uses the [NVIDIA MAISI sampler][source] to generate synthetic
T1-weighted MRI volumes. It uses 30 steps and guidance 15 to produce
128 × 256 × 256 NIfTI volumes at 1.25 × 1 × 1 mm spacing.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the
allocated card's render node. The launcher downloads the
[denoiser and VAE][weights] from Hugging Face under NVIDIA's noncommercial
research license.

```sh
tianyi/platforms/MUXI_C500/nv_generate_mr/run.sh --output-dir /outputs/nv_generate_mr
```

The [IXI evaluation][evaluation] compares 100 generated volumes against
100 fixed T1 reference volumes. It measures RadImageNet FID on the central
40% of slices in each plane. The mean FID was 15.00900 on C500 and
14.96838 on A100 in the archived runs.

```sh
python3 -m evaluation.ixi_fid.evaluate_MUXIC500 --model nv_generate_mr
```

[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[source]: https://github.com/NVIDIA-Medtech/NV-Generate-CTMR
[weights]: https://huggingface.co/nvidia/NV-Generate-MR/tree/47a4af30645063be184a322a24ed872c26a9b57f
[evaluation]: ../../../../evaluation/ixi_fid/README.md
