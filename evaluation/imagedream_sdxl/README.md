# ImageDream SDXL example evaluation

This evaluation uses the armor and Daenerys examples, with seeds 42 and 43.
CLIP ViT-L/14 compares the reference image with each of the four generated
views. The final score weights both examples equally.
[Dataset](https://huggingface.co/datasets/Peng-Wang/ImageDream)

Run the Diffusers port on A100 or on a C500 with the shared image built and
`MUXI_RENDER_DEVICE` set.

```sh
python3 -m evaluation.imagedream_sdxl.evaluate --model multi_view_diffusion
python3 -m evaluation.imagedream_sdxl.evaluate_MUXIC500
```

The C500 release scored 0.844923. The C500 and A100 archives scored 0.845555
and 0.843095 with the same CPU evaluator. Use `--score-only` to score existing
views.

## ImageDream pixel model

The [original ImageDream model](../../tianyi/platforms/MUXI_C500/imagedream/README.md)
uses the same two RGBA examples and seeds 42 and 43. On both platforms,
CLIP ViT-L/14 runs on the GPU and compares each generated view with
`condition.png`, the image after compositing. The mean CLIP cosine was
0.855147 on A100 and 0.855357 on C500. These scores measure semantic
similarity across the eight views of the two examples.

```sh
python3 -m evaluation.imagedream_sdxl.evaluate --model imagedream
python3 -m evaluation.imagedream_sdxl.evaluate_MUXIC500 --model imagedream \
  --output-dir outputs/imagedream/imagedream_sdxl_muxic500
```

Add `--score-only` to reuse the saved conditions and views.
