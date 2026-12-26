# ActionMesh on MetaX C500

[ActionMesh](https://github.com/facebookresearch/actionmesh) reconstructs an
animated 3D mesh from a video or a sequence of frames. TripoSG creates a
reference mesh in 100 steps. ActionMesh then estimates its deformation over
time in 30 steps. The [A100 inference code](../../../models/actionmesh/infer.py)
uses the low-memory preset, FP16 for TripoSG and BF16 for temporal inference.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500), set
`MUXI_RENDER_DEVICE` to the allocated render node and place your video in
`outputs/clip.mp4`. The runner downloads [ActionMesh](https://huggingface.co/facebook/ActionMesh),
[TripoSG](https://huggingface.co/VAST-AI/TripoSG) and
[RMBG](https://huggingface.co/briaai/RMBG-1.4) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/actionmesh/run.sh \
  --input /outputs/clip.mp4 --seed 42 --output-dir /outputs/meshes
```

The runner writes a GLB mesh for each frame and saves the deformation arrays.
The C500 image runs DISO surface extraction on the CPU.

## Evaluation

[ActionBench](../../../../evaluation/actionmesh_actionbench/README.md) measures
shape and motion on the same 16-frame sample as the A100 run.

```sh
python3 -m evaluation.actionmesh_actionbench.evaluate_MUXIC500
```

See the [FAIR Noncommercial Research License](https://github.com/facebookresearch/actionmesh/blob/d5c01f5045df55819e337369c9617f603c667e00/LICENSE.txt)
for the terms of use.
