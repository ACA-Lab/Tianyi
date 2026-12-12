# NovelAI Diffusion Anime V2 on MetaX C500

[NovelAI Anime V2](https://huggingface.co/NovelAI/nai-anime-v2) generates
anime-style illustrations from text. The runner downloads the V2 UNet and
VAE from Hugging Face and uses the [Stable Diffusion 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
CLIP encoder and tokenizer from ModelScope.

## Generate an image

Use the shared C500 image and select your allocated render node. Run from
the repository root.

```sh
bash tianyi/platforms/MUXI_C500/nai_anime_v2/run.sh \
  --prompt 'a small train crossing a bridge in the mountains' --seed 42 \
  --output /outputs/nai_anime_v2/train.png
```

## Evaluate on GenEval

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nai_anime_v2
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and
CPU seeds 42–141. Each image uses 50 DDIM steps at 512 × 512 and guidance
7.5. For the same A100 settings, run the Python module below in the A100
environment with Diffusers 0.36.0 and Transformers 4.51.3. It selects
the penultimate CLIP layer with `clip_skip=1`. The archived A100 launcher
uses the last layer. Copy the GenEval request file to a separate A100
output directory mounted at `/outputs`.

```sh
python3 -m tianyi.platforms.MUXI_C500.nai_anime_v2.infer --requests /outputs/requests.jsonl
```
