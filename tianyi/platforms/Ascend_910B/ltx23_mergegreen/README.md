# LTX-2.3 MergeGreen on Ascend 910B

[MergeGreen](https://huggingface.co/siraxe/MergeGreen_IC-lora_ltx2.3) keeps the first and last 16 frames of a 97-frame clip and fills the gap. The runner downloads the [weights](../../../models/ltx23_mergegreen/config.json).

```sh
bash tianyi/platforms/Ascend_910B/ltx23_mergegreen/run.sh --video /outputs/input.mp4 \
  --prompt 'The car follows the road around the bend.' --output /outputs/transition.mp4
```

Measure frame differences on five [VC-Bench](https://huggingface.co/datasets/kevinson7515/VC-Bench) clips.

```sh
TIANYI_ASCEND_PYTHONPATH=/opt/ComfyUI:/opt/comfy:/opt/wan \
  bash scripts/run_ascend910b.sh -m evaluation.vcbench_transition.evaluate_ascend910b --output /outputs/mergegreen
```
