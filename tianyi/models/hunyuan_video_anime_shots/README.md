# HunyuanVideo AnimeShots

AnimeShots merges its rank-32 LoRA into 320 native HunyuanVideo linear layers at scale 1. The one-A100 run uses BF16, CPU offload, FlashAttention and a tiled VAE to sample 129 frames at 960 × 544 and 24 fps. The sampler uses 50 steps, flow shift 7, guidance 1 and embedded guidance 6. It adds the author’s `anime` prefix to prompts that need it. [Adapter](https://huggingface.co/trojblue/HunyuanVideo-lora-AnimeShots/tree/6c66e6ee7bb7ab65cc8a3e18b06c76a12549142e) · [Native checkpoint](https://huggingface.co/tencent/HunyuanVideo/tree/6204ad6aea1a77ff5aba337c88278bb9500eb37d)

The first run extracts the Llama text encoder from LLaVA using the author’s preparation method. It caches the result with the native checkpoint and CLIP paths in the Torch cache. [Author’s checkpoint layout](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/e748c73ac064728bf6bd15b1cdb8161e55a4f331/ckpts/README.md) · [Component versions](config.json)

```sh
bash tianyi/models/hunyuan_video_anime_shots/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/anime-shots.mp4
```

Run `M002095-t2v-09` decoded all 15 videos. The mean across 16 VBench dimensions was **0.549064**. [VBench T2V evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model hunyuan_video_anime_shots
```
