# One-to-All DAVIS pose adherence

```sh
python3 -m evaluation.one_to_all_davis.evaluate
```

The benchmark uses 15 fixed 41-frame windows from the DAVIS 2017 validation split and the first lab-coat frame as the reference. It scores indices 0, 4, 8, …, 40 in each clip. WanPose estimates the 17 body joints in the source and generated PNGs on CPU. A source-visible joint is correct when the detected joint is within 10% of the source body bounding-box diagonal. Frames without visible source joints are left out of the clip average. The final result is the mean of the 15 clip scores, written to `scores.json`.

DAVIS 2017 provides the RGB controls. This metric measures agreement between estimated poses. The input archive is licensed CC BY-NC 4.0. [DAVIS 2017](https://davischallenge.org/davis2017/code.html)

## MetaX C500

The evaluator prepares controls from the same 15 DAVIS validation clips
as A100 and scores the same 11 raw frames per clip on CPU.
[Inference setup](../../tianyi/platforms/MUXI_C500/one_to_all_13b/README.md)

```sh
python3 -m evaluation.one_to_all_davis.evaluate_MUXIC500
```
