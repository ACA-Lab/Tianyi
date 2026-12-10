# T3-Video VBench

```bash
GPU_ID=0 python -m evaluation.t3_video_vbench.evaluate
```

The evaluator uses the repository's 15 frozen VBench prompts with seeds 42–56. It scores 15 dimensions on the original 3840×2176 videos and runs the RAFT-backed dynamic-degree judge on 960×544 copies. Both use all 81 frames at 16 fps. The mean of the 16 dimensions is a proxy score, recorded as **0.623814**.

Use `--score-only` to score existing clips under `videos/` in the output directory. The evaluator writes `vbench_metrics.json` there.

## MetaX C500

Run the 15-prompt evaluation with the shared C500 image and your assigned
render node. The evaluator uses the same FFmpeg 4.4.2 scaling parameters
as A100 and passes the 960 × 544 copies to the dynamic degree judge.
[Inference setup](../../tianyi/platforms/MUXI_C500/t3_video/README.md)

```sh
python3 -m evaluation.t3_video_vbench.evaluate_MUXIC500
```
