# SSD-1B Anime v2 on MLU590

SSD-1B Anime v2 uses an anime fine-tuned UNet with the Segmind SSD-1B pipeline. The launcher downloads the pinned base and [author checkpoint](https://huggingface.co/furusu/SSD-1B-anime/tree/90951664710d030d97a4eb14f272085b69f6fbad). The archived GenEval settings use FP16, 1024 × 1024 images, 30 DDIM steps and guidance 7.

```sh
bash tianyi/platforms/MLU_590/ssd_1b_anime_v2/run.sh --prompt 'An anime illustration of a bookshop at sunset' --seed 42 --output /outputs/ssd_anime.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ssd_1b_anime_v2
```

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts and scores the generated images on CPU.
