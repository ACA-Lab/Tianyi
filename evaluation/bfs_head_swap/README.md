# BFS Head Swap Syn-Vis50

```bash
GPU_ID=0 python -m evaluation.bfs_head_swap.evaluate --model bfs_head_swap
```

The evaluator uses the [50 frozen Syn-Vis pairs](../synvis_faces/) with the body image first and the reference head second. ImgEdit Judge grades prompt compliance, visual naturalness and physical detail. The archived mean is **4.55 / 5 = 0.91**.

## MetaX C500

The evaluator uses the same 50 pairs, prompt and seeds. [C500 inference](../../tianyi/platforms/MUXI_C500/bfs_head_swap/README.md)

```sh
python3 -m evaluation.bfs_head_swap.evaluate_MUXIC500 --model bfs_head_swap
```

[Blitz](../../tianyi/platforms/MUXI_C500/blitz_head_swap/README.md) uses the same 50 pairs with the merged DarkBeast BF16 checkpoint and five Euler steps. ImgEdit Judge uses automatic device placement on the assigned card, as on A100.

```sh
python3 -m evaluation.bfs_head_swap.evaluate_MUXIC500 --model blitz_head_swap
```
