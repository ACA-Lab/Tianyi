# UnfilteredAI NSFW-GEN Anime v2 on MetaX C500

[Anime v2](https://huggingface.co/UnfilteredAI/NSFW-GEN-ANIME-v2/tree/747da7b12ef4799518fcd1fb47940803d02f73ee)
is an SDXL model for anime illustrations. The C500 runner uses the
[A100 settings](../../../models/unfilteredai_anime_v2/config.json) with FP16
weights, 50 Euler ancestral steps, guidance 7.5 and an empty negative prompt.
The CPU generator supplies the noise for each 512 × 512 image.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The launcher downloads the
model from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/unfilteredai_anime_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt using seeds 42–141 and runs the detector on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unfilteredai_anime_v2
```
