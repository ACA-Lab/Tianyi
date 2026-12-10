# MeshAnything

Reconstruct a low-polygon mesh on one CUDA 12.4 A100 with the [official MeshAnything checkpoint](https://huggingface.co/Yiwen-ntu/MeshAnything). The input is an N×6 NumPy array of XYZ coordinates and unit normals with at least 4,096 rows.

Example input · [cube-points.npy](cube-points.npy)

```bash
tianyi/models/meshanything/run.sh --input /workspace/tianyi/models/meshanything/cube-points.npy --output /outputs/generated.obj
```

```bash
python3 -m evaluation.meshanything_gso.evaluate
```

The archived A100 run reconstructed one [Google Scanned Objects tableware mesh](https://fuel.gazebosim.org/1.0/GoogleResearch/models/TABLEWARE_SET) with seed 42. The evaluator samples 2,048 positions from that mesh, estimates their normals over 20 neighbors and duplicates the samples to fill the 4,096-point input. It independently RMS-normalizes the predicted and reference vertices and computes symmetric mean squared nearest-neighbor distance. The archived value was **0.016385283755958234**. This diagnostic measures fidelity on one mesh whose geometry also supplies the input point cloud. Use `--score-only` to score an existing output.

Reference mesh © 2020 Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
