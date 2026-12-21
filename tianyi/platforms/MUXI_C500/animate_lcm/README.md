# AnimateLCM on MetaX C500

[AnimateLCM](https://huggingface.co/wangfuyun/AnimateLCM) adds a motion adapter
and a distilled LoRA to [epiCRealism](https://huggingface.co/emilianJR/epiCRealism)
to generate a short video from a prompt. The first run downloads the revisions
pinned in the [A100 configuration](../../../models/animate_lcm/config.json).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The A100 entry point runs
in FP16 with model CPU offload. It uses six LCM steps, guidance 2.0 and LoRA
scale 0.8. The MP4 contains 16 frames at 512 × 512 and 10 fps.

```sh
bash tianyi/platforms/MUXI_C500/animate_lcm/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

Run [VBench T2V](../../../../evaluation/vbench_t2v/README.md) from the repository
root. It generates one clip for each of 15 prompts with seeds 42–56 and reports
the mean across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animate_lcm
```

The 15 clips scored **0.711649** on C500 and **0.709262** on A100.
