# LTX-2 Fluid Burst on Ascend 910B

The runner downloads the [LTX-2 weights](https://huggingface.co/Lightricks/LTX-2), [Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2) and [LoRA](https://huggingface.co/oumoumad/fluid-burst). It generates 65 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx2_fluid_burst/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2_fluid_burst/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx2_fluid_burst
```
