# LTX-2 DeepZoom

Load the style adapter at strength 1 with the LTX-2 19B FP8 development checkpoint and the distilled adapter at strength 0.5. The workflow samples video and audio with eight Euler ancestral CFG++ steps, CFG 4 and the recorded sigma sequence. [Adapter](https://huggingface.co/oumoumad/deepzoom-lora/tree/b4e8459bbb4c9047e95d50c0aa7303fb2e6d2345) · [Workflow](../ltx19_t2v_workflow.json)

```sh
bash tianyi/models/ltx2_deepzoom/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2_deepzoom/sample.mp4
```

Run `M001496-deepzoom-t2v15-20261125` generated 65 frames at 576 × 320 and nominal 24 fps on one A100. It used the 15 frozen VBench prompts with seeds 42–56 and omitted the `DEEPZOOM` trigger phrase. All 15 clips decoded. The 16-dimension T2V proxy mean was **0.6162606408983359**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx2_deepzoom
```
