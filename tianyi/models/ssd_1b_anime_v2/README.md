# SSD-1B Anime v2

Generate an image on one A100.

```sh
bash tianyi/models/ssd_1b_anime_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/ssd_1b_anime_v2/bench.png
```

The run used `ssd-1b-anime-v2.safetensors` for the UNet and the Segmind SSD-1B text encoders, tokenizers and VAE. It generated 1024 × 1024 images in FP16 with 30 DDIM steps, guidance 7 and a CUDA random generator. The negative prompt is frozen in the sampling configuration. [Anime checkpoint](https://huggingface.co/furusu/SSD-1B-anime/tree/90951664710d030d97a4eb14f272085b69f6fbad) · [Segmind SSD-1B](https://huggingface.co/segmind/SSD-1B/tree/60987f37e94cd59c36b1cba832b9f97b57395a10) · [Sampling parameters](config.json)

Run the complete GenEval protocol.

```sh
python3 evaluation/geneval/evaluate.py --model ssd_1b_anime_v2
```

The archived detector marked 78/80 single-object and 11/20 two-object images correct. The mean category accuracy is **0.7625**. [GenEval protocol](../../../evaluation/geneval/README.md)
