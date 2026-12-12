# UnfilteredAI NSFW-GEN Anime on MetaX C500

NSFW-GEN Anime generates anime-style images from text. The [A100 loader](../../../models/unfilteredai_anime/infer.py)
downloads the [SDXL pipeline](https://huggingface.co/UnfilteredAI/NSFW-GEN-ANIME/tree/f87144a121504f9596f84ec83feb3bff3acd1f8a)
on first use. It loads the default safetensors files, runs the two text
encoders and U-Net in FP16, and uses FP32 for VAE decoding.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card. The runner uses 50 Euler
ancestral steps at 512 × 512 with guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/unfilteredai_anime/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The [GenEval evaluator](../../../../evaluation/geneval/README.md) uses the
first 100 prompts with CPU seeds 42–141 and an empty negative prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unfilteredai_anime
```
