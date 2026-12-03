# LTX-2 Fluid Burst

Load the style adapter at strength 1 with the LTX-2 19B FP8 development checkpoint and the distilled adapter at strength 0.5. The workflow samples video and audio with eight Euler ancestral CFG++ steps, CFG 4 and the recorded sigma sequence. [Adapter](https://huggingface.co/oumoumad/fluid-burst/tree/670d5b3698faec871f1f50c0703ff9b7ccbaf500) · [Workflow](../ltx19_t2v_workflow.json)

```sh
bash tianyi/models/ltx2_fluid_burst/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2_fluid_burst/sample.mp4
```

Run `M001497-fluid-burst-t2v15-20261125` generated 65 frames at 576 × 320 and nominal 24 fps on one A100. It used the 15 frozen VBench prompts with seeds 42–56 and omitted the `FLUIDBURST` trigger phrase. All 15 clips decoded. The 16-dimension T2V proxy mean was **0.626552**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx2_fluid_burst
```
