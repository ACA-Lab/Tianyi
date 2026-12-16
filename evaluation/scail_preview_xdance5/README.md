# SCAIL-Preview on X-Dance

The evaluator downloads [five pairs](fixtures.json) from
[X-Dance](https://huggingface.co/datasets/MCG-NJU/X-Dance), three from
Video-Complex and two from Video-Simple. It takes the first 65 frames of each
pose video and uses seeds 42 through 46 in fixture order.

## A100

```sh
GPU_ID=0,1,2,3,4 python3 -m evaluation.scail_preview_xdance5.evaluate
```

## MetaX C500

Follow the [single-card setup](../../tianyi/platforms/MUXI_C500/scail_preview/README.md)
and run the evaluator from the repository root.

```sh
python3 -m evaluation.scail_preview_xdance5.evaluate_MUXIC500
```

The evaluator saves the clips under `outputs/scail_preview/xdance-muxic500/videos/`
and writes `vbench_metrics.json` in the parent directory. Add `--score-only`
to rescore those clips on CPU.

## Results

The mean across ten VBench-I2V dimensions was **0.753119** on A100 and
**0.760134** on C500. The camera-motion dimension uses a static camera label
for each clip. This five-clip score measures video quality. It does not
measure how closely the motion follows the supplied pose.
