# HunyuanVideo T2V Q4_K_M on MLU590

[HunyuanVideo](https://huggingface.co/city96/HunyuanVideo-gguf) generates a video from a text prompt. This [workflow](../../../models/hunyuan_video_t2v_q4_k_m/workflow.json) uses the Q4_K_M transformer and a BF16 video VAE. The first run downloads the four checkpoints listed in the [shared configuration](../../../models/hunyuan_video_t2v_q4_k_m/config.json) from Hugging Face.

## Inference

Run from the repository root with the shared MLU590 image.

```sh
bash tianyi/platforms/MLU_590/hunyuan_video_t2v_q4_k_m/run.sh \
    --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

The sampler runs 50 Euler steps with guidance 6 and shift 7. Each clip has 49 frames at 1280 × 720 and 16 fps. To fit the sequence in memory, MLU590 processes 4,096 queries at a time while keeping all keys and values.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuan_video_t2v_q4_k_m
```

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with seeds 42–56. The mean over 16 dimensions was **0.620932** on MLU590 and **0.618840** on A100.
