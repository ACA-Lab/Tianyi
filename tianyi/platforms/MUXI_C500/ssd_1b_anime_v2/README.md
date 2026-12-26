# SSD-1B Anime v2 on MetaX C500

SSD-1B Anime v2 is an anime-style image generation checkpoint that replaces the U-Net in Segmind SSD-1B. Both platforms use the same FP16 weights, 1024 × 1024 output, 30 DDIM steps, guidance 7.0, and seeded CUDA noise. [Published U-Net](https://huggingface.co/furusu/SSD-1B-anime/tree/90951664710d030d97a4eb14f272085b69f6fbad) · [SSD-1B base](https://huggingface.co/segmind/SSD-1B/tree/60987f37e94cd59c36b1cba832b9f97b57395a10)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned base and U-Net from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/ssd_1b_anime_v2/run.sh \
  --prompt 'an anime illustration of a summer festival' --seed 42 \
  --output /outputs/festival.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.78125** on C500 and **0.7625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ssd_1b_anime_v2
```
