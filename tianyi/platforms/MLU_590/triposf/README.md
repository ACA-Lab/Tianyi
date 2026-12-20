# TripoSF on MLU590

TripoSF reconstructs a mesh through a sparse VAE. This launcher uses the
author's 256-to-1024 checkpoint, normalizes the input mesh, and reconstructs
its surface from 819,200 sampled points with normals.
[Author implementation](https://github.com/VAST-AI-Research/TripoSF/tree/b97b749aa5726fb64ceec359a4ef8e61e79279c7) ·
[Checkpoint](https://huggingface.co/VAST-AI/TripoSF/tree/b2b9757572417d34767d88b36a81c43153f0b818)

## Inference

Save the source mesh as `outputs/mesh.obj` in the repository root.

```sh
bash tianyi/platforms/MLU_590/triposf/run.sh --mesh /outputs/mesh.obj --seed 42 --output /outputs/reconstruction.obj
```

## Evaluation

```sh
python3 evaluation/dora_triposf/evaluate_MLU590.py --model triposf
```

Evaluation downloads five Dora Level 1 meshes and reports symmetric
Chamfer-L1 in normalized mesh coordinates. Small differences in sparse
reductions can change the vertex and face counts between runs.
[Dora evaluation](../../../../evaluation/dora_triposf/README.md)
