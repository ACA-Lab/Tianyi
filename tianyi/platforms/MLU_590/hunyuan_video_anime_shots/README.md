# HunyuanVideo AnimeShots on MLU590

[AnimeShots](https://huggingface.co/trojblue/HunyuanVideo-lora-AnimeShots/tree/6c66e6ee7bb7ab65cc8a3e18b06c76a12549142e) is a rank-32 LoRA for anime-style videos. The sampler merges it into 320 layers of [HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo/tree/6204ad6aea1a77ff5aba337c88278bb9500eb37d) at scale 1 and adds the `anime` prefix if needed.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the [pinned components](../../../models/hunyuan_video_anime_shots/config.json) from Hugging Face and extracts the Llama text encoder from LLaVA. The MLU runs the BF16 transformer and FP16 encoders and VAE. Idle layers move back to host memory.

The A100 and MLU launchers use 50 steps, flow shift 7, guidance 1 and embedded guidance 6. Each clip has 129 frames at 960 × 544 and 24 fps.

```sh
bash tianyi/platforms/MLU_590/hunyuan_video_anime_shots/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/anime-shots.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on CPU using seeds 42–56. The 16-dimension mean was **0.556427** on MLU590 and **0.549064** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuan_video_anime_shots
```
