# Kohaku XL Delta on MetaX C500

Kohaku XL Delta is an SDXL checkpoint for anime illustrations. Describe the scene with short tags or a caption.
The first run downloads the [SDXL weights](https://huggingface.co/KBlueLeaf/Kohaku-XL-Delta/tree/ba7c1aeabc3cc6b3b01fd9688d6554d5940c0854)
from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/kohaku_xl_delta/run.sh \
  --prompt 'a lighthouse by the sea at dusk, clouds, warm light' --seed 42 \
  --output /outputs/kohaku_xl_delta/example.png
```

The [A100 benchmark](../../../models/kohaku_xl_delta/config.json) and this
runner both generate 512 × 512 images with 50 Euler steps, guidance 7.5,
an empty negative prompt and a seeded CPU generator. The pipeline runs in
FP16 and decodes with the VAE in FP32. The [model card](https://huggingface.co/KBlueLeaf/Kohaku-XL-Delta/blob/ba7c1aeabc3cc6b3b01fd9688d6554d5940c0854/README.md#resolution)
suggests larger images for illustration work.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 553 original
prompts and seeds 42–594 on both platforms.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kohaku_xl_delta --full
```

The runner saves images and scores in
`outputs/kohaku_xl_delta/geneval553_muxic500/`. Add `--score-only`
to reuse the generated images.
