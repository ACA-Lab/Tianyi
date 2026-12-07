# Z-Anime

Z-Anime generates anime-style images with a Z-Image transformer and a Qwen3-4B text encoder. C500 and A100 use the same BF16 transformer, VAE and text encoder. The pipeline generates 1024 × 1024 images with 40 FlowMatch Euler steps, guidance 4.0 and a device random generator. [Published weights](https://huggingface.co/SeeSee21/Z-Anime/tree/0f5fb51464638a2f7328a1d74590281e63e1fde2)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the weights from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/z_anime/run.sh \
  --prompt 'an anime-style illustration of a tram in the rain' --seed 42 --output /outputs/tram.png
```

The separate GenEval evaluator runs the 100 frozen prompts and scores the generated images. Both archived runs scored 0.95000. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_anime
```
