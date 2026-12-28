# NV-Generate-MR-Brain on Ascend 910B

Generate a 256 × 256 × 128 T1-weighted brain MRI volume at 0.94 × 0.94 × 1.36 mm spacing. The runner downloads [the denoiser](https://huggingface.co/nvidia/NV-Generate-MR-Brain) and [VAE](https://huggingface.co/nvidia/NV-Generate-CT) from Hugging Face.

```bash
tianyi/platforms/Ascend_910B/nv_generate_mr_brain/run.sh --output-dir /outputs/nv_generate_mr_brain
```

Compare 100 generated volumes with [IXI](https://brain-development.org/ixi-dataset/) using [2.5D FID](../../../../evaluation/ixi_fid/). Pass `--score-only` to reuse saved volumes.

```bash
python3 -m evaluation.ixi_fid.evaluate_ascend910b --model nv_generate_mr_brain
```

IXI is provided by the Biomedical Image Analysis Group at Imperial College London under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
