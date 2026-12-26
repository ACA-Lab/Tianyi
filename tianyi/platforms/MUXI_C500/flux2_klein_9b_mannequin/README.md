# FLUX.2 Klein 9B Mannequin on MetaX C500

Mannequin edits clothing photos for product displays. Both platforms use the same one-megapixel ComfyUI graph with adapter strength 1, four Euler steps, CFG 1 and CPU-seeded noise. The first run downloads the pinned [Mannequin LoRA](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-Mannequin/tree/c909b6ec31ff07dcc58be94e8419df50a480cf8d), [Klein 9B checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216), [FP8 text encoder](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) and [small decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a). Set `HF_TOKEN` to a token with access to the checkpoint.

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [portrait.jpg](../../../models/flux2_klein_9b_mannequin/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_9b_mannequin/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_mannequin/portrait.jpg \
  --prompt 'Change the background to a garden.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_9b_mannequin
```

The accepted C500 run scored **0.814** on the same 50 samples as A100, which scored **0.800**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
