# Dreamlike Anime 1.0 on MetaX C500

Dreamlike Anime 1.0 generates anime-style illustrations from text. C500 reuses the A100 FP16 pipeline with 512 × 512 output, 25 DDIM steps, guidance 7.5, and the same negative prompt. Its launcher enables the A100-compatible GPU random generator used during C500 acceptance. [Published model](https://huggingface.co/dreamlike-art/dreamlike-anime-1.0/tree/dd5f188f512fc922786abf5efcec25d5f807dd1e)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights and configuration from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dreamlike_anime_1_0/run.sh \
  --prompt 'an anime illustration of a hillside railway' --seed 42 --output /outputs/railway.png
```

## Evaluation

With the shared GenEval scorer, the archived 100-prompt outputs scored **0.76250** on C500 and **0.73125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamlike_anime_1_0
```
