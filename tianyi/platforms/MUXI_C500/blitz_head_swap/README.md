# FLUX.2 Klein 9B Blitz Head Swap on MetaX C500

Blitz replaces the head in a base image using a separate reference. The workflow uses the merged DarkBeast V2 BFS BF16 checkpoint and five Euler steps with CFG 1. The runner downloads the pinned checkpoint on the first run. [DarkBeast weights](https://huggingface.co/kkangnom/FLUX.2-klein-9B-Blitz-ComfyUI/tree/baede6203f20251d6a4474b18477be9884cb8056)

## Inference

Build the shared image, set `MUXI_RENDER_DEVICE` to the allocated C500 render node, and list the base image before the reference in `requests.jsonl`. [C500 setup](../whitebox_cartoonizer/README.md) · [JSONL example](../bfs_head_swap/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/images bash tianyi/platforms/MUXI_C500/blitz_head_swap/run.sh \
  --requests /assets/requests.jsonl
```

## Evaluation

The [Syn-Vis evaluation](../../../../evaluation/bfs_head_swap/README.md) uses 50 image pairs and seeds 42–91. ImgEdit Judge scores prompt compliance, visual naturalness and physical detail. The mean scores were **0.906** on C500 and **0.926** on A100.

```sh
python3 -m evaluation.bfs_head_swap.evaluate_MUXIC500 --model blitz_head_swap
```
