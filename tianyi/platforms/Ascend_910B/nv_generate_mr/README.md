# NV-Generate-MR on Ascend 910B

Generate a 128 × 256 × 256 T1-weighted MRI volume at 1.25 × 1 × 1 mm spacing. The runner downloads [the denoiser and VAE](https://huggingface.co/nvidia/NV-Generate-MR) from Hugging Face.

```bash
tianyi/platforms/Ascend_910B/nv_generate_mr/run.sh --output-dir /outputs/nv_generate_mr
```

Compare 100 generated volumes with [IXI](https://brain-development.org/ixi-dataset/) using [2.5D FID](../../../../evaluation/ixi_fid/). Pass `--score-only` to reuse saved volumes.

```bash
python3 -m evaluation.ixi_fid.evaluate_ascend910b --model nv_generate_mr
```

IXI is provided by the Biomedical Image Analysis Group at Imperial College London under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
