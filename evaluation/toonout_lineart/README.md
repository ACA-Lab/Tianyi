# ToonOut anime lineart

The [ToonOut test split](https://huggingface.co/datasets/joelseytre/toonout/tree/75aa491e642ad7259780f9ec5a10e89bd30c3a5b)
provides 15 action images and 10 pose images by Muratori, Seytre and
collaborators (2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The evaluator downloads the two archives from Hugging Face and selects the
[25 recorded images](samples.json) in order.

[LineartAnimeDetector](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)
extracts lines from the source and generated images. The prompt is
“anime style illustration of a character” for every image. Seeds run from
42 to 66. Grayscale values above 128 count as foreground. A line pixel
matches if it lies within a two-pixel elliptical tolerance of the other map.
The mean of the 25 F1 scores measures how well the output preserves the
input lines. It does not measure prompt adherence.

## MetaX C500

Run the [Anime Lineart model](../../tianyi/platforms/MUXI_C500/controlnet_sd15_lineart_anime_toonout25/README.md)
and detector on a single C500 from the repository root.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_lineart_anime_toonout25
```

The evaluator saves requests, conditions, generated images and `result.json`
under `outputs/controlnet_sd15_lineart_anime_toonout25/toonout_lineart25_muxic500/`.
Add `--score-only` to score existing images again.
