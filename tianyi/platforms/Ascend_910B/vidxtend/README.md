# VidXTend on Ascend 910B

Continue eight frames with [VidXTend](https://huggingface.co/benjamin-paine/vidxtend) and [OpenCLIP ViT-H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K). The runner downloads both checkpoints.

```bash
bash tianyi/platforms/Ascend_910B/vidxtend/run.sh \
  --frames /workspace/tianyi/models/vidxtend/context-{001..008}.png \
  --prompt "An illustrated character waves" --seed 42 --output-dir /outputs/continuation
```

Score the next eight frames on 15 [MSR-VTT clips](../../../../evaluation/msrvtt_vidxtend/). Use `--score-only` to reuse the generated PNGs.

```bash
bash tianyi/platforms/Ascend_910B/vidxtend/run.sh --evaluate
```
