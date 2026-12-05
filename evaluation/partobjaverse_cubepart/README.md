# CubePart on PartObjaverse-Tiny

```bash
GPU_ID=0,1 python -m evaluation.partobjaverse_cubepart.evaluate
```

This run reproduces the archived single-object evaluation on the first object of the frozen 25-object subset. It uses seven named parts, seed 42, 128,000 input surface samples, 10 denoising steps and CFG 7.5. The fixture downloads the official mesh and per-face semantic labels. [PartObjaverse-Tiny (2024, CC BY-NC 4.0)](https://huggingface.co/datasets/yhyang-myron/PartObjaverse-Tiny/tree/86509c37429a4df292d7f22f4d00f5cd7993a5a2)

The scorer independently normalizes the reconstructed and reference objects to their whole-object bounding boxes, samples 10,000 surface points per part and computes the mean of the seven symmetric squared Chamfer distances. The archived mean was **0.04211575684844736**. This is a one-object geometry comparison. Pass `--score-only` to reuse the seven GLBs in the output directory's `generated/` subfolder.
