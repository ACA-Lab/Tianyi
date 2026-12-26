# MeshCoder office-table evaluation

The fixture is the MeshGPT office-table demo model. The evaluator centers and scales the source mesh, then samples 16,384 points with seed 91020260930. [Office-table source](https://github.com/MarcusLoppe/meshgpt-pytorch/blob/8985669c284bd01740e6890b654a288a37896856/demo_mesh/office%20table.glb)

```bash
bash scripts/run_a100.sh a100-cu124-meshcoder python -m evaluation.meshcoder_table.evaluate \
    --output-dir /outputs/table
```

Run the [MeshCoder inference and renderer](../../tianyi/models/meshcoder/README.md) on the prepared points, then score the mesh.

```bash
bash scripts/run_a100.sh a100-cu124-meshcoder python -m evaluation.meshcoder_table.evaluate \
    --output-dir /outputs/table --prediction /outputs/table/prediction.ply
```

The score averages Euclidean nearest-neighbor distances in both directions. Each mesh is sampled at 20,000 surface points with seed 42. The two point clouds are independently normalized by their bounding-box diagonals and aligned with up to 20 rigid ICP iterations. The archived single-table Chamfer-L1 score is **0.006941038269197607**. Training overlap is unknown.

## MetaX C500

The C500 evaluator uses the same table mesh, point count, sampling seed and Chamfer-L1 scorer. It prepares the point cloud and scores the mesh after the separate Blender step. [C500 inference and rendering](../../tianyi/platforms/MUXI_C500/meshcoder/README.md)

```sh
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/meshcoder/deps:/opt/tianyi/clean-fid \
  bash scripts/run_muxic500.sh --cpu -m evaluation.meshcoder_table.evaluate_MUXIC500 --output-dir /outputs/table
```

After inference and rendering, run the same command with `--prediction /outputs/table/prediction.ply`. The C500 reconstruction measured **0.0069410383** Chamfer-L1 on the table fixture.
