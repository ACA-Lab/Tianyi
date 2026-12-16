# NAI Anime v1 Full on MetaX C500

[NAI Anime v1 Full](https://huggingface.co/NovelAI/nai-anime-v1-full) generates anime illustrations using the released UNet and VAE with [Stable Diffusion v1.4](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4) text components. The C500 runner sets `clip_skip=2` explicitly, as in the author's recipe and the archived A100 run. It generates a 512 × 512 image in FP16 using 20 DDIM steps and guidance 7.5.

## Inference

Build the shared image from the repository root and select a card. The first run downloads the model from Hugging Face and the CLIP encoder and tokenizer from ModelScope.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/nai_anime_v1_full/run.sh \
  --prompt 'A hillside town overlooking the sea, anime illustration' \
  --seed 42 --output /outputs/town.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nai_anime_v1_full
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images and averages the single-object and two-object accuracies.
