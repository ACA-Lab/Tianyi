# Text2Video-Zero Avatar on MLU590

[PAIR’s Avatar checkpoint](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-avatar/tree/4821e46548785b23b888b75154256876a7983a21) animates a text prompt using DreamBooth weights. This example needs only text. The [A100 settings](../../../models/text2video_zero_avatar/config.json) give four 512 × 512 frames at 4 fps, with motion strengths of 1 horizontally and 0 vertically.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once. The first run downloads the checkpoint from Hugging Face. One MLU590 runs 50 PNDM steps in FP16 with guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/text2video_zero_avatar/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/avatar.mp4
```

## Evaluation

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates 15 clips and scores them on CPU. The mean across 16 dimensions was **0.712446** on MLU590 and **0.716808** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model text2video_zero_avatar
```
