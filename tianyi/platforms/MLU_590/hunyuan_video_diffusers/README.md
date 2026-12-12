# HunyuanVideo Diffusers on MLU590

[HunyuanVideo](https://huggingface.co/hunyuanvideo-community/HunyuanVideo/tree/e8c2aaa66fe3742a32c11a6766aecbf07c56e773)
generates a video from a text prompt. The [A100 settings](../../../models/hunyuan_video_diffusers/config.json)
produce 61 frames at 512 × 320 and 15 fps, using 30 flow-matching steps and guidance 6.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face. The CPU generates the initial
noise and holds idle components. The transformer runs in BF16 on the MLU, and the
text encoders and tiled VAE run in FP16.

```bash
bash tianyi/platforms/MLU_590/hunyuan_video_diffusers/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuan_video_diffusers
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with
seeds 42–56. The mean over 16 dimensions was **0.691915** on MLU590 and
**0.665729** on A100.
