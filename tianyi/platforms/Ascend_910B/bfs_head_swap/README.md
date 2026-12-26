# BFS Head Swap on Ascend 910B

The [sample request](../../../models/bfs_head_swap/sample-request.jsonl) lists the base image first and the reference portrait second. The runner downloads Klein 9B from ModelScope and the [BFS adapter](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap) and [RMBG weights](https://huggingface.co/1038lab/RMBG-2.0) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/bfs_head_swap/run.sh --requests /workspace/tianyi/models/bfs_head_swap/sample-request.jsonl
```

Evaluate 50 [Syn-Vis](https://huggingface.co/datasets/retowyss/Syn-Vis-v0) portrait pairs with ImgEdit Judge.

```bash
python3 -m evaluation.bfs_head_swap.evaluate_ascend910b --model bfs_head_swap
```
