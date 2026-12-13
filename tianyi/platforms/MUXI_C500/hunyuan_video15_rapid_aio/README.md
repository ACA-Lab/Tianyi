# HunyuanVideo 1.5 Rapid AIO on MetaX C500

Rapid AIO v1 turns a text prompt into a 640 × 640 video. The C500 runner uses
the [A100 workflow](../../../models/hunyuan_video15_rapid_aio/workflow.json)
with six ER-SDE steps, the beta scheduler, shift 8 and guidance 1. It samples
and decodes in FP16, then writes 121 frames at 16 fps as H.264.

## Inference

Set `MUXI_RENDER_DEVICE` to the assigned render node. The shared C500 image
runs ComfyUI and downloads the [v1 checkpoint](https://huggingface.co/Phr00t/HunyuanVideo-1.5-Rapid-AIO/tree/5235cdcd600d6a14367c4794d541dd90df22822c)
on first use.

```bash
bash tianyi/platforms/MUXI_C500/hunyuan_video15_rapid_aio/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the 15 A100
prompts and seeds 42–56. It scores the clips on CPU and reports the mean
over 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video15_rapid_aio
```
