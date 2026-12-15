# Vintedois Diffusion v0.2

[Vintedois](https://huggingface.co/22h/vintedois-diffusion-v0-2/tree/20ca5b0d821f190652e41865fa4a2a5584e2ef33)
is a Stable Diffusion fine-tune for short prompts. The optional
`estilovintedois` prefix emphasizes the model's style.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference),
set `MUXI_RENDER_DEVICE` to the allocated render node and run from the
repository root. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/vintedois_diffusion_v0_2/run.sh \
  --prompt 'estilovintedois a cabin by a mountain lake' --seed 44 \
  --output /outputs/vintedois_diffusion_v0_2/cabin.png
```

This entry uses the [A100 loader](../../../models/vintedois_diffusion_v0_2/infer.py)
with the [authors' example settings](https://huggingface.co/22h/vintedois-diffusion-v0-2/blob/20ca5b0d821f190652e41865fa4a2a5584e2ef33/README.md#example-prompts).
It generates 512 × 512 images in FP16 with 30 Euler Ancestral steps and
guidance 7.5. Each prompt has its own device generator.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 553 original
prompts without the style prefix and seeds 42–594.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vintedois_diffusion_v0_2 --full
```

Images and scores go to `outputs/vintedois_diffusion_v0_2/geneval553_muxic500/`.
Add `--score-only` to score existing images. For an A100 comparison, run
this same inference module on A100 with the generated request list. The
standalone A100 entry defaults to 25 PNDM steps.
