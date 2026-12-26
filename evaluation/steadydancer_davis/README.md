# SteadyDancer on DAVIS-2017

The evaluation uses three human-motion clips from the official DAVIS-2017 validation split: breakdance, dance-twirl, and parkour. Each clip supplies an identity frame and 81 uniformly selected driving frames, center-cropped to 832×480. The author pose aligner prepares both pose conditions. Seeds are 42, 43, and 44.

```bash
GPU_ID=0,1,2,3 python3 -m evaluation.steadydancer_davis.evaluate
```

The scorer compares DWPose joints on every fifth output frame to the aligned guide. A joint matches within 10% of the guide bounding-box diagonal. Missing predictions count as misses. The result is a pose-control proxy on these clips, with training overlap unknown. The archived A100 run matched 503 of 792 joints, giving PCK@0.10 of 0.63510101010101.

- [DAVIS-2017](https://davischallenge.org/challenge2017/index.html)
- [DWPose implementation](https://github.com/IDEA-Research/DWPose) and [ONNX checkpoints](https://huggingface.co/ZheWang123/UniAnimate-DiT)

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/steadydancer_14b/README.md) to prepare the shared A100 rounding table. The evaluator downloads DAVIS-2017 and the pose weights, generates the same three 81-frame clips and runs the A100 scoring code on CPU.

```bash
python3 -m evaluation.steadydancer_davis.evaluate_MUXIC500
```

The archived C500 run matched 499 of 792 joints across 51 scored frames, giving PCK@0.10 of 0.630051. The evaluator writes per-frame counts and the overall score to `outputs/steadydancer_davis_c500/pose_pck.json`.
