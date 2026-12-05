# BFS Head Swap Syn-Vis50

```bash
GPU_ID=0 python -m evaluation.bfs_head_swap.evaluate --model bfs_head_swap
```

The evaluator uses the [50 frozen Syn-Vis pairs](../synvis_faces/) with the body image first and the reference head second. ImgEdit Judge grades prompt compliance, visual naturalness and physical detail. The archived mean is **4.55 / 5 = 0.91**.
