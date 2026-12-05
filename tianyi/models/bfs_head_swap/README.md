# BFS Head Swap Klein 9B

Swap a head using a base image and a reference head. The launcher downloads the pinned Klein 9B, BFS rank-64 adapter and RMBG 2.0 assets. The original ComfyUI graph removes the reference background and samples four LCM steps with CFG 1. [BFS model card](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap/tree/c758d55502463bc5eb281326c107d0850d7a8b4a)

Pass a JSONL request with the base image first and the reference head second.

```json
{"image":["/outputs/base.png","/outputs/reference.png"],"prompt":"head_swap: replace the head in Picture 1 with the head in Picture 2.","seed":42,"output":"/outputs/edited.png"}
```

```bash
GPU_ID=0 tianyi/models/bfs_head_swap/run.sh --requests /outputs/requests.jsonl
```

See the [Syn-Vis evaluation](../../../evaluation/bfs_head_swap/). The image includes the [ComfyUI-RMBG source and GPL-3.0 license](https://github.com/1038lab/ComfyUI-RMBG/tree/2e001e616706616f00b0afd5d150736d79721fca).
