# MeshGPT-preview on Ascend 910B

Generate a low-poly OBJ with [MeshGPT-preview](https://huggingface.co/MarcusLoren/MeshGPT-preview) and the [BGE text encoder](https://huggingface.co/BAAI/bge-base-en-v1.5).

```bash
bash tianyi/platforms/Ascend_910B/meshgpt_preview/run.sh --prompt lamp --seed 42 --output /outputs/meshgpt_preview/lamp.obj
```

The [GSO evaluation](../../../../evaluation/meshgpt_gso/) compares a lamp and a table with scans of the same categories using Chamfer-L1.

```bash
bash tianyi/platforms/Ascend_910B/meshgpt_preview/run.sh --evaluate --output-dir /outputs/meshgpt_preview/gso2-ascend910b
```
