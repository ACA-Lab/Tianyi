# ActionMesh on MLU590

[ActionMesh](https://github.com/facebookresearch/actionmesh) turns a short video into a sequence of meshes with the same topology. The MLU runs TripoSG and the temporal model. DISO extracts the initial surface on the CPU.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and put a video or a folder of frames under `outputs/`. The launcher downloads [ActionMesh](https://huggingface.co/facebook/ActionMesh), [TripoSG](https://huggingface.co/VAST-AI/TripoSG) and [RMBG](https://huggingface.co/briaai/RMBG-1.4) from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/actionmesh/run.sh \
    --input /outputs/clip.mp4 --seed 42 --output-dir /outputs/meshes
```

The low-memory preset uses 100 steps for the first mesh and 30 for motion. The output directory contains one GLB per frame and the deformation arrays.

## Evaluation

```sh
python3 evaluation/actionmesh_actionbench/evaluate_MLU590.py --model actionmesh
```

[ActionBench](https://huggingface.co/datasets/facebook/actionbench) uses the same 16-frame example as the [A100 evaluation](../../../../evaluation/actionmesh_actionbench/). The scorer aligns 10,000 points and measures Chamfer distance on 100,000 points. See `outputs/actionmesh/actionbench/actionbench.csv` for CD-3D, CD-4D and CD-Motion. Use `--score-only` to reuse the meshes.
