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
