# LTX-2 Clay Stop Motion

Load the style adapter at strength 1 with the LTX-2 19B FP8 development checkpoint and the distilled adapter at strength 0.5. The workflow samples video and audio with eight Euler ancestral CFG++ steps, CFG 4 and the recorded sigma sequence. [Adapter](https://huggingface.co/oumoumad/clay-stop-motion-lora-ngtvspc/tree/5fc7d38796412e7b0d89a399532c4d58b4047145) · [Workflow](../ltx19_t2v_workflow.json)

```sh
bash tianyi/models/ltx2_clay_stop_motion/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2_clay_stop_motion/sample.mp4
```

Run `M001495-b1-vbench15-20261124` generated 65 frames at 576 × 320 and nominal 24 fps on one A100. It used the 15 frozen VBench prompts with seeds 42–56 and omitted the `NGTVSPC` trigger phrase. All 15 clips decoded. The 16-dimension T2V proxy mean was **0.6587205827060015**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx2_clay_stop_motion
```
