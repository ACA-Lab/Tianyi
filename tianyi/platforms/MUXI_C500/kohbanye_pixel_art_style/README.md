# Kohbanye Pixel Art Style on MetaX C500

Kohbanye fine-tuned Stable Diffusion for pixel art. The first run downloads
the [Diffusers weights](https://huggingface.co/kohbanye/pixel-art-style/tree/6231a110c002a2dbcb845fcc0b69f075aa2cd381)
from Hugging Face. Add `pixelartstyle` to your prompt to request the style,
as in the [author's example](https://huggingface.co/kohbanye/pixel-art-style/blob/6231a110c002a2dbcb845fcc0b69f075aa2cd381/README.md).

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/kohbanye_pixel_art_style/run.sh \
  --prompt 'an astronaut riding a horse, pixelartstyle' --seed 42 \
  --output /outputs/kohbanye_pixel_art_style/astronaut.png
```

The runner uses the [A100 settings](../../../models/kohbanye_pixel_art_style/config.json)
for 512 × 512 images in FP16, with 50 PNDM steps, guidance 7.5 and an empty
negative prompt. A seeded CPU generator supplies the initial noise.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the 553 original
prompts and seeds 42–594. It does not add `pixelartstyle`.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kohbanye_pixel_art_style --full
```

The runner saves images and scores in
`outputs/kohbanye_pixel_art_style/geneval553_muxic500/`. Add `--score-only`
to reuse the generated images.
