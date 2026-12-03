# Z-Anime

Generate an image on one A100 with the publisher’s Diffusers transformer, VAE and BF16 Qwen3-4B text encoder. The archived run used the pipeline’s default 1024 × 1024 dimensions, 40 steps, guidance 4 and a CUDA generator. [Published weights](https://huggingface.co/SeeSee21/Z-Anime/tree/0f5fb51464638a2f7328a1d74590281e63e1fde2) · [Sampling settings](config.json)

```sh
bash tianyi/models/z_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_anime/bench.png
```

GenEval accepted 80/80 single-object and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_anime
```
