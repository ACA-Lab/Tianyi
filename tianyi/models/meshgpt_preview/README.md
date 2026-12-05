# MeshGPT-preview

Generate a low-poly OBJ from a category prompt on one A100. The launcher fetches the original MeshGPT-preview checkpoint and the pinned BGE text encoder. Generation uses greedy sampling and a 1,500-token limit. [Model card](https://huggingface.co/MarcusLoren/MeshGPT-preview) · [MeshGPT PyTorch](https://github.com/lucidrains/meshgpt-pytorch)

```sh
bash tianyi/models/meshgpt_preview/run.sh \
  --prompt lamp --seed 42 --output /outputs/lamp.obj
```

[Two-object GSO evaluation](../../../evaluation/meshgpt_gso/)
