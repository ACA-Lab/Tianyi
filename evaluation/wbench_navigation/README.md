# WBench first-turn navigation

```bash
evaluation/wbench_navigation/run.sh --output outputs/hunyuan-gamecraft-wbench
```

This runs Hunyuan-GameCraft on the first interaction of 15 fixed
[WBench](https://huggingface.co/datasets/meituan-longcat/WBench) cases. It uses
the original case prompts and movement commands with seeds 42–56. The two
stages each use one A100 and share the CUDA 12.4 image.

MegaSAM tracks the camera trajectory. The
[WBench evaluator](https://github.com/meituan-longcat/WBench) computes
navigation Accuracy for each trajectory. The launcher writes the per-case
scores and their mean to `metrics.json`. The archived run scored
`0.7273615654777977` with 15 valid tracks. This score covers first-turn Accuracy
on the frozen subset. Full WBench NavScore requires multi-turn trajectories.
