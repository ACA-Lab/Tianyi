# ActionMesh

Generate a sequence of animated meshes from a video or a directory of frames. The launcher downloads the pinned ActionMesh, TripoSG and RMBG checkpoints from Hugging Face. It runs one A100 with the author's low-memory configuration and writes per-frame GLBs and deformation arrays.

Example input · [mug-motion.mp4](mug-motion.mp4)

```bash
GPU_ID=0 tianyi/models/actionmesh/run.sh \
  --input /workspace/tianyi/models/actionmesh/mug-motion.mp4 --output-dir /outputs/meshes
```

The [ActionBench evaluation](../../../evaluation/actionmesh_actionbench/) uses Meta's ActionMesh and ActionBench research materials. ActionMesh is available under Meta's [FAIR Noncommercial Research License](https://github.com/facebookresearch/actionmesh/blob/d5c01f5045df55819e337369c9617f603c667e00/LICENSE.txt), which is included with the upstream code in the image.

Mesh extraction uses [DISO by Sarah Wei](https://github.com/SarahWeiii/diso), distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
