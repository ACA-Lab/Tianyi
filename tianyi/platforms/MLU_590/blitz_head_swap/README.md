# FLUX.2 Klein 9B Blitz Head Swap on MLU590

Blitz transfers a head from a reference image to a base portrait. ComfyUI
uses RMBG-2.0 to isolate the reference head and runs five Euler steps at CFG 1.
The launcher downloads the pinned DarkBeast V2 BFS BF16 checkpoint.
[Model weights](https://huggingface.co/kkangnom/FLUX.2-klein-9B-Blitz-ComfyUI/tree/baede6203f20251d6a4474b18477be9884cb8056)

## Inference

Use the [BFS JSONL format](../bfs_head_swap/README.md), with the base portrait
first and the reference head second.

```bash
bash tianyi/platforms/MLU_590/blitz_head_swap/run.sh --requests /outputs/requests.jsonl
```

## Evaluation

The evaluator downloads 50 Syn-Vis portrait pairs and scores the head swaps
with ImgEdit Judge.

```bash
python3 evaluation/bfs_head_swap/evaluate_MLU590.py --model blitz_head_swap
```
