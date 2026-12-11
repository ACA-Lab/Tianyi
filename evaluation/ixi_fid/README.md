# IXI 2.5D FID on MetaX C500

[NV-Generate-MR-Brain][muxi-brain] and [NV-Generate-MR][muxi-mr] use
seeds 42–141 and the same 100 IXI
reference volumes, voxel spacing and slice ranges as A100. The scorer
downloads the T1 archive from the [IXI dataset][ixi] site and averages
RadImageNet FID across the three anatomical planes.

```sh
python3 -m evaluation.ixi_fid.evaluate_MUXIC500 --model nv_generate_mr_brain
python3 -m evaluation.ixi_fid.evaluate_MUXIC500 --model nv_generate_mr
```

Use `--score-only --output-dir /path/to/run` when the numbered NIfTI
volumes are already in that run's `generated` directory.

[muxi-brain]: ../../tianyi/platforms/MUXI_C500/nv_generate_mr_brain/README.md

[ixi]: https://brain-development.org/ixi-dataset/
[muxi-mr]: ../../tianyi/platforms/MUXI_C500/nv_generate_mr/README.md
