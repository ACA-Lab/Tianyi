# FLUX.2 Klein 9B Blitz Head Swap

Replace the head in a base image using a separate reference. The launcher uses the merged DarkBeast V2 BFS BF16 checkpoint and the archived five-step Euler workflow with CFG 1. The [public Hugging Face mirror](https://huggingface.co/kkangnom/FLUX.2-klein-9B-Blitz-ComfyUI/blob/baede6203f20251d6a4474b18477be9884cb8056/DarkBeast-Klein9b-V2-BFS-BF16-ComfyUI.safetensors) contains the checkpoint with the archived SHA-256.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [full-person.jpg](full-person.jpg) · [portrait.jpg](portrait.jpg)

```bash
GPU_ID=0 tianyi/models/blitz_head_swap/run.sh --requests /workspace/tianyi/models/blitz_head_swap/sample-request.jsonl
```

Use the [BFS JSONL format](../bfs_head_swap/) with the base image first and the reference head second.

```bash
GPU_ID=0 python -m evaluation.bfs_head_swap.evaluate --model blitz_head_swap
```

The archived ImgEdit Judge mean on the [50 Syn-Vis pairs](../../../evaluation/bfs_head_swap/) is **4.63 / 5 = 0.926**.
