# TripoSF VAE on Ascend 910B

The runner downloads the [TripoSF checkpoint](https://huggingface.co/VAST-AI/TripoSF/tree/b2b9757572417d34767d88b36a81c43153f0b818) and reconstructs a mesh from 819,200 surface samples.

```bash
bash tianyi/platforms/Ascend_910B/triposf/run.sh --mesh /workspace/tianyi/models/triposf/cube.obj --output /outputs/reconstruction.obj
python3 -m evaluation.dora_triposf.evaluate_ascend910b
```

The evaluation downloads five meshes from [Dora-bench-256](https://huggingface.co/datasets/aruichen/Dora-bench-256) and reports mean symmetric Chamfer-L1.
