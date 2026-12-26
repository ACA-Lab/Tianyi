# NV-Generate-MR-Brain on MetaX C500

NV-Generate-MR-Brain uses NVIDIA's [MAISI sampler][source] to generate
synthetic T1-weighted brain MRI volumes. The workflow uses 30 steps and
guidance 2 to produce 256 × 256 × 128 NIfTI volumes at
0.94 × 0.94 × 1.36 mm spacing.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the
allocated card's render node. The launcher downloads the
[denoiser][weights] and [VAE][vae] from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/nv_generate_mr_brain/run.sh \
  --output-dir /outputs/nv_generate_mr_brain
```

The [IXI evaluation][evaluation] compares 100 generated volumes with
the same 100 T1 references and central slice ranges as A100. The archived
mean 2.5D FID was 20.14213 on C500 and 20.19136 on A100.

```sh
python3 -m evaluation.ixi_fid.evaluate_MUXIC500
```

[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[source]: https://github.com/NVIDIA-Medtech/NV-Generate-CTMR
[weights]: https://huggingface.co/nvidia/NV-Generate-MR-Brain/tree/ef9759bf221265b2704569cdeeac20bbf03b62ee
[vae]: https://huggingface.co/nvidia/NV-Generate-CT/tree/430f2c82a96dce44b455de5876d43a5a9f753cb2
[evaluation]: ../../../../evaluation/ixi_fid/README.md
