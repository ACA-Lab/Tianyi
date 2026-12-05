# ConsisID-preview VBench

The evaluation uses the authors' second reference photograph with the archived street-scene prompt and seed 42. It runs the 10 official VBench 0.1.5 custom-input judges on the 49-frame clip. The archived unweighted mean was **0.6485688474171709**. This one-example score describes generated video quality. [Reference image and prompt](fixture.json) · [VBench](https://github.com/Vchitect/VBench)

```bash
GPU_ID=0 python3 evaluation/consisid_vbench/evaluate.py
```

To score an existing `generated.mp4`, pass `--score-only --output-dir <directory>`. The evaluator writes `vbench_metrics.json` and the official per-dimension files.
