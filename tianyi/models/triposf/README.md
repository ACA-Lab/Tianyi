# TripoSF VAE

Reconstruct a mesh on one A100 using the TripoSF geometry VAE. The archived run sampled 819,200 points on each normalized input with a 256³ input grid and a 1024³ extraction grid. [Checkpoint](https://huggingface.co/VAST-AI/TripoSF/tree/b2b9757572417d34767d88b36a81c43153f0b818)

Example input · [cube.obj](cube.obj)

```sh
bash tianyi/models/triposf/run.sh --mesh /workspace/tianyi/models/triposf/cube.obj --output /outputs/reconstruction.obj
python3 evaluation/dora_triposf/evaluate.py --model triposf
```

Mean symmetric Chamfer-L1 was **0.004790750773807919** on the five archived Dora Level 1 meshes. [Evaluation protocol](../../../evaluation/dora_triposf/README.md)
