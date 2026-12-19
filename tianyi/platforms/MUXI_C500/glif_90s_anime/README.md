# 90s Anime Art on MetaX C500

[90s Anime Art](https://huggingface.co/glif/90s-anime-art) is a LoRA for
[FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev). It gives
text-to-image outputs the look of hand-drawn 1990s animation.

## Generate an image

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. The shared
C500 image fetches the base model from ModelScope and the LoRA from
Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/glif_90s_anime/run.sh \
  --prompt 'a white wizard in a forest' --seed 42 --output /outputs/wizard.png
```

The [A100 settings](../../../models/glif_90s_anime/config.json) use FP16
for sampling and FP32 for VAE decoding. Each 1024 × 1024 image takes
28 steps with guidance 3.5 and a 256-token T5 limit. On C500, attention
uses 1,024 queries per block, computes scores over all keys in FP32 and
returns FP16 outputs.

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) scores 100 images
generated with CPU seeds 42–141. The final score averages single-object
and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model glif_90s_anime
```
