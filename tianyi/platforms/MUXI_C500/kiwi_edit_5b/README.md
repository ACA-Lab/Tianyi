# Kiwi-Edit 5B on MetaX C500

Kiwi-Edit changes a source video according to a text prompt. The shared
C500 image loads the published Diffusers checkpoint, runs 50 denoising
steps in BF16, and keeps the source frame rate. The archived settings pass
`guidance_scale=5.0` and `tiled=True` to the pinned pipeline, which uses
positive-prompt conditioning and the VAE's default decoding path.
[Model and pipeline](https://huggingface.co/linyq/kiwi-edit-5b-instruct-reference-diffusers/tree/2760d8197b6bdb49181bce8cceb2da781568b766)

Follow the [C500 setup](../README.md#setup) and put the source video in `outputs/input.mp4`.

```sh
bash tianyi/platforms/MUXI_C500/kiwi_edit_5b/run.sh \
  --video /outputs/input.mp4 --prompt 'Make the sky look like a watercolor painting.' \
  --output /outputs/edited.mp4
```

## Evaluation

The [LOVEU evaluation](../../../../evaluation/kiwi_loveu/) uses 15 videos
and reports PickScore and two CLIP metrics.

Use `--score-only` to evaluate clips already in the output directory.

```sh
python3 -m evaluation.kiwi_loveu.evaluate_MUXIC500
```
