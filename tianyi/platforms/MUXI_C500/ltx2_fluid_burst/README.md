# LTX-2 Fluid Burst on MetaX C500

[Fluid Burst](https://huggingface.co/oumoumad/fluid-burst) adds liquid burst
effects to text-to-video generation. The [A100 workflow](../../../models/ltx19_t2v_workflow.json)
uses the [LTX-2 19B FP8 checkpoint](https://huggingface.co/Lightricks/LTX-2),
[Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2), Fluid Burst at
strength 1 and the distilled LoRA at 0.5. The first run downloads all four files.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Place the
[shared A100 lookup table](../pyramid_flow_sd3/README.md#inference)
in `outputs/a100-trig.npz`. The two initial draws use the CPU. The seven
ancestral draws use the table for FP32 rounding.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/ltx2_fluid_burst/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/fluid.mp4
```

The sampler uses eight Euler ancestral CFG++ steps and CFG 4. The output
contains 65 frames at 576 × 320 and 24 fps with audio.

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [VBench](../../../../evaluation/vbench_t2v/README.md)
uses 15 prompts with seeds 42–56. The CPU mean over 16 dimensions was
**0.652235** on C500 and **0.626552** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_fluid_burst
```
