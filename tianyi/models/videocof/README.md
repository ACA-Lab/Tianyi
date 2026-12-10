# VideoCoF

Edit a source video with Wan2.1 T2V 14B, VideoCoF and the FusionX LoRA. The
author's fast pipeline uses four UniPC steps in BF16 and writes the 33 edited
frames at 10 fps. [Author code](https://github.com/knightyxp/VideoCoF/tree/f45b8009616b3ef8e2024a7da585249b4c74fc2b) · [Weights](https://huggingface.co/XiangpengYang/VideoCoF/tree/766ff88960ec689d86695d96edb8a570ad16cfc0)

Example input · [mug-motion.mp4](mug-motion.mp4)

```sh
bash tianyi/models/videocof/run.sh --video /workspace/tianyi/models/videocof/mug-motion.mp4 \
    --prompt 'Make the cup blue.' --seed 42 --output-dir /outputs/edited
GPU_ID=0,1,2,3 bash scripts/run_a100.sh a100-cu124-videocof \
    python -m evaluation.videocof.evaluate
```

The first command writes `/outputs/edited/gen_source.mp4`. The evaluation
downloads the first 25 sorted IDs per task from VideoCoF-Bench and scores the
generated videos with the author's CLIP and DINO evaluator. The archived run
used four A100s with one model copy per GPU.

| Videos scored | CLIP-T logit | CLIP-F | Q-edit | DINO temporal |
| --- | --- | --- | --- | --- |
| 100/100 | 26.897969 | 0.991529 | 26.669527 | 0.986729 |

[Benchmark dataset](https://huggingface.co/datasets/XiangpengYang/VideoCoF-Bench/tree/db9c5e4c36f9cc0ea6ef0a735441bbe89577e390)
