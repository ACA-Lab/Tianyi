# MagicMotion on MagicBench

From the repository root, generate the 15 videos and extract frames 0, 12, 24, 36, and 48. The evaluation downloads the pinned [MagicBench](https://huggingface.co/datasets/quanhaol/MagicBench) inputs and uses seed 42 for every case, as recorded in the A100 runs.

```bash
python -m evaluation.magicmotion_magicbench.evaluate
```

Copy `review/boxes_template.json` to `review/boxes.json` under `outputs/magicmotion_magicbench`. Replace each `null` with the boxes observed in the corresponding review PNG as normalized `[x0, y0, x1, y1]` coordinates. The review PNG suffixes 01 through 05 follow the anchor order above. Use an empty list when the frame has no visible instances to annotate. Keep the video hashes.

```bash
TIANYI_OUTPUT_DIR="$PWD/outputs/magicmotion_magicbench" \
  bash scripts/run_a100.sh a100-cu124-py310-cpu python -m evaluation.magicmotion_magicbench.score \
    --output-dir /outputs --annotations /outputs/review/boxes.json
```

The trajectory proxy uses maximum-IoU one-to-one matching at each anchor and averages over the source boxes. Unmatched targets contribute zero. The scorer reports extra predictions separately. Source mask order is mapped to video frame order. The dataset's original frame-index correspondence remains unverified.

The archived run scored 0.4480698653604541 across 293 targets. `archived_boxes.json` contains the annotations for that run, bound to the archived video hashes.
