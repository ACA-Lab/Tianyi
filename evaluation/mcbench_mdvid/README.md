# MC-Bench MD-Vid

Evaluate MotionPro on the 15 archived MC-Bench scenes. The script downloads the official inputs and CoTracker checkpoint, generates 16 frames per scene and writes the per-scene distances and mean to `metrics.json`. Lower MD-Vid is better.

```bash
scripts/run_a100.sh a100-cu124-motionpro python -m evaluation.mcbench_mdvid.evaluate \
  --output-dir outputs/mcbench_mdvid
```

The archived mean is 6.826238 pixels. Use `--skip-generation` to score predictions already in the output directory.

## MetaX C500

The evaluation downloads the same MC-Bench archive and CoTracker weights
from Hugging Face. Export the 15 A100 augmentation tensors into the
evaluation output directory, then run the C500 evaluator with that directory
available on both hosts. The two stages use seeds 42–56.

```sh
export TIANYI_OUTPUT_DIR=/path/to/mcbench
scripts/run_a100.sh a100-cu124-motionpro python -m evaluation.mcbench_mdvid.evaluate \
  --output-dir /outputs --export-augmentation

bash tianyi/platforms/MUXI_C500/motionpro/run.sh \
  -m evaluation.mcbench_mdvid.evaluate_MUXIC500 --output-dir /outputs
```

The evaluator generates 16 frames per scene and scores all 15 clips. Use
`--skip-generation` to rescore existing clips. [MC-Bench data and CoTracker weights](https://huggingface.co/HiDream-ai/MotionPro/tree/8cbd7601e22b9468a000ce75eb5f60dbb29e77d1)

The paired run scored 6.702440 pixels on C500 and 6.826335 pixels on A100
using the same evaluator, a relative difference of 1.81%.
