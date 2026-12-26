# ConsisID-preview VBench

The evaluation uses the authors' second reference photograph with the archived street-scene prompt and seed 42. It runs the 10 official VBench 0.1.5 custom-input judges on the 49-frame clip. The archived unweighted mean was **0.6485688474171709**. This one-example score describes generated video quality. [Reference image and prompt](fixture.json) · [VBench](https://github.com/Vchitect/VBench)

```bash
GPU_ID=0 python3 evaluation/consisid_vbench/evaluate.py
```

To score an existing `generated.mp4`, pass `--score-only --output-dir <directory>`. The evaluator writes `vbench_metrics.json` and the official per-dimension files.

## MetaX C500

Follow the [ConsisID setup](../../tianyi/platforms/MUXI_C500/consisid_preview/README.md#inference)
to prepare the two lookup tables. The evaluator downloads the reference image
in [fixture.json](fixture.json), generates one 49-frame clip and runs the ten
custom-input VBench judges on CPU. The mean measures video quality only.

```sh
python3 -m evaluation.consisid_vbench.evaluate_MUXIC500
```

Use `--score-only --output-dir <directory>` to score an existing `generated.mp4`.
