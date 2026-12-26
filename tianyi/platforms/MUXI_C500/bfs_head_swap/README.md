# BFS Head Swap on MetaX C500

BFS replaces the head in a base image with a head from a second image. The C500 runner uses the original ComfyUI workflow with Klein 9B, the rank-64 BFS adapter, and RMBG 2.0. It uses four LCM steps with CFG 1 and downloads the pinned model files on the first run. [BFS checkpoint](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap/tree/c758d55502463bc5eb281326c107d0850d7a8b4a)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example inputs · [sample-request.jsonl](../../../models/bfs_head_swap/sample-request.jsonl) · [full-person.jpg](../../../models/bfs_head_swap/full-person.jpg) · [portrait.jpg](../../../models/bfs_head_swap/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/bfs_head_swap/run.sh \
  --requests /workspace/tianyi/models/bfs_head_swap/sample-request.jsonl
```

## Evaluation

The original ImgEdit Judge scored the archived C500 outputs **0.926** and the A100 outputs **0.910** on 50 Syn-Vis pairs. [Syn-Vis evaluation](../../../../evaluation/bfs_head_swap/README.md)

```sh
python3 -m evaluation.bfs_head_swap.evaluate_MUXIC500 --model bfs_head_swap
```
