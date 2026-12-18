# HunyuanVideo AnimeShots on MetaX C500

[AnimeShots](https://huggingface.co/trojblue/HunyuanVideo-lora-AnimeShots) gives [HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo) an anime style. The runner applies the rank-32 adapter to 320 linear layers at scale 1 and adds the `anime` prefix once. The BF16 transformer uses PyTorch attention on one C500 with CPU offload and tiled VAE decoding.

## Inference

[Build the shared image](../README.md#setup) from the repository root and select your card. The first run downloads the weights from Hugging Face and prepares the [LLaVA](https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-transformers) and [CLIP](https://huggingface.co/openai/clip-vit-large-patch14) text encoders in the shared cache.

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_video_anime_shots/run.sh \
  --prompt 'A person swimming in the ocean' \
  --seed 42 --output /outputs/swimmer.mp4
```

The [A100 settings](../../../models/hunyuan_video_anime_shots/config.json) use 50 steps, flow shift 7, guidance 1 and embedded guidance 6. Each clip has 129 frames at 960 × 544 and 24 fps.

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video_anime_shots
```

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on CPU and reports the mean of 16 dimensions.
