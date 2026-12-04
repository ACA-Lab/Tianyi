# MVSplat

Render novel views on one A100 using the RealEstate10K checkpoint and the author's DTU preset. Pass a chunked dataset containing posed RGB images, and select the context and target view indices in the author’s JSON format. [Author source](https://github.com/donydchen/mvsplat/tree/01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01) · [Checkpoint](https://huggingface.co/dylanebert/mvsplat/blob/124fd69083b1207b3ebcc1ba91e5ab673ce60cd1/re10k.ckpt)

```bash
bash scripts/run_a100.sh a100-cu124-mvsplat python -m tianyi.models.mvsplat.infer \
    --dataset /outputs/dtu/dataset --output-dir /outputs/mvsplat
```

Use `--index` for a custom scene index. Images are written under `dtu/views2`. The rasterizer is distributed under its research and evaluation license. [Evaluation](../../../evaluation/mvsplat_dtu/README.md) · [Rasterizer license](https://github.com/dcharatan/diff-gaussian-rasterization-modified/blob/1250c420ebb945f0dce9945086e22faab9157c92/LICENSE.md)
