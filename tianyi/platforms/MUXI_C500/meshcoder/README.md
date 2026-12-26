# MeshCoder on MetaX C500

MeshCoder (M000910) turns a point cloud into editable Blender instructions. It takes an NPZ with `points` of shape `(1, 16384, 3)`, uses FP32 model weights and decodes greedily with a 5,000-token limit. Accept the checkpoint’s Hugging Face terms and set `HF_TOKEN` for the first download. [Author source](https://github.com/InternRobotics/MeshCoder/tree/2f7b3e45ee515caf6bb152a2fad06a1298612496) · [Checkpoint](https://huggingface.co/InternRobotics/MeshCoder/tree/f1490abdbce75db6886b88bcfce9fbec250b5596)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and prepare the table point cloud using the evaluation instructions. Then generate the instructions and render the mesh.

```sh
bash tianyi/platforms/MUXI_C500/meshcoder/run.sh --points /outputs/table/points.npz --output /outputs/table/generated.py
bash tianyi/platforms/MUXI_C500/meshcoder/render.sh outputs/table/generated.py outputs/table/prediction.ply
```

## Evaluation

Run the first command to prepare the table point cloud. Run the second after inference and rendering to score the mesh against the same table reference. [Dataset and scoring](../../../../evaluation/meshcoder_table/README.md)

```sh
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/meshcoder/deps:/opt/tianyi/clean-fid \
  bash scripts/run_muxic500.sh --cpu -m evaluation.meshcoder_table.evaluate_MUXIC500 --output-dir /outputs/table
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/meshcoder/deps:/opt/tianyi/clean-fid \
  bash scripts/run_muxic500.sh --cpu -m evaluation.meshcoder_table.evaluate_MUXIC500 \
  --output-dir /outputs/table --prediction /outputs/table/prediction.ply
```
