# SomethingV2.2 on MetaX C500

SomethingV2.2 generates anime illustrations from text. The first run downloads
[the model and its built-in VAE](https://huggingface.co/NoCrypt/SomethingV2_2/tree/e3f7b49fdc4d9d0320babb464c8b1deea8e39dde)
and the [EasyNegative embedding](https://huggingface.co/datasets/gsdf/EasyNegative/tree/60067b257337df8d7879142d870944fe4c6ab20d)
from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. From the repository root, run

```bash
bash tianyi/platforms/MUXI_C500/something_v2_2/run.sh \
  --prompt 'masterpiece, best quality, landscape' --seed 42 \
  --output /outputs/something_v2_2/landscape.png
```

The [author's example](https://huggingface.co/NoCrypt/SomethingV2_2/blob/e3f7b49fdc4d9d0320babb464c8b1deea8e39dde/README.md#recommended-settings)
uses DPM++ 2M Karras with guidance 7 and Clip Skip 2 for both prompts.
The first pass takes 20 steps at 440 × 592. The second enlarges the latent
by 1.65 using nearest-exact interpolation and runs 13 steps at strength 0.53.
The text encoder and U-Net run in FP16. Both platforms use the built-in VAE
in FP32 to decode the enlarged latent into a 720 × 976 image.

## Evaluation

Run all 553 [GenEval prompts](../../../../evaluation/geneval/README.md#somethingv22)
with the same settings.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model something_v2_2 --full
```

Images and scores go to `outputs/something_v2_2/geneval553_muxic500/`.
Add `--score-only` to rescore saved images.
