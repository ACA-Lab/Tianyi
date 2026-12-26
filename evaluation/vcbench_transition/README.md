# VC-Bench transition proxy

The five windows are positions 40–44 of the frozen, sorted VC-Bench-derived
subset. Each window provides 16 context frames on both ends and 65 held-out
frames in the middle. The evaluator compares the generated and reference RGB
differences at 160 × 90 over transitions 15→16 through 80→81, then averages
over the five clips. Lower is better. MergeGreen scored **0.01195179990270814**
on this diagnostic subset. [VC-Bench source videos](https://huggingface.co/datasets/kevinson7515/VC-Bench)

```sh
bash scripts/run_a100.sh a100-cu124-ltx23-deblur python \
  -m evaluation.vcbench_transition.evaluate
```

Use `--score-only` to evaluate videos already present in the output directory.

## MetaX C500

Set `MUXI_RENDER_DEVICE` to the allocated render node. The evaluator uses
the same five public source windows, prompts, and seeds 82–86 as A100.

```sh
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/av-17.1:/opt/tianyi/transformers-4.57:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
bash scripts/run_muxic500.sh -m evaluation.vcbench_transition.evaluate_MUXIC500 \
  --output /outputs/ltx23_mergegreen
```
