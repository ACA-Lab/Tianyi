# ColoringBookRedmond V2 on MetaX C500

[ColoringBookRedmond V2](https://huggingface.co/artificialguybr/ColoringBookRedmond-V2)
is an SDXL LoRA for black-and-white coloring pages. The C500 runner uses the
[A100 settings](../../../models/coloringbook_redmond_v2/config.json) with
FP16 weights, LoRA scale 1, 20 Euler steps and guidance 5 at 512 × 512.

## Inference

[Build the shared image and select one card](../README.md#setup). The first
run downloads SDXL Base 1.0 from ModelScope and the LoRA from Hugging Face.

Run these commands once on an A100 to match the initial noise and the
Euler scheduler’s rounding. Reuse `a100-trig.npz` if you already have it.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.coloringbook_redmond_v2.capture
```

Copy `outputs/a100-trig.npz` and `outputs/euler-sqrt.z` to `outputs/` on
the C500 host. From the repository root, run

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/coloringbook_redmond_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

C500 uses 77-row blocks for CLIP-G and fixed FP16 blocks for the UNet
while keeping the Euler schedule and the adapter scale.

## Evaluation

Keep the same card and asset directory selected.
[GenEval](../../../../evaluation/geneval/README.md) generates the first 100
prompts with seeds 42–141 and runs the detector on the C500. The overall
score averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model coloringbook_redmond_v2
```
