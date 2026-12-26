# Kurzgesagt Style Finetune on MetaX C500

This DreamBooth checkpoint adapts Stable Diffusion 1.5 to illustrations from Kurzgesagt videos. Add `kurzgesagt style` to a description for that effect.

The first run downloads the [Diffusers weights](https://huggingface.co/questcoast/SD-Kurzgesagt-style-finetune/tree/e9894369a511e3c1713ab9f5661058702e421278)
from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/kurzgesagt_style_finetune/run.sh \
  --prompt 'a whale swimming among the stars, kurzgesagt style' --seed 42 \
  --output /outputs/kurzgesagt_style_finetune/example.png
```

The runner uses the [A100 settings](../../../models/kurzgesagt_style_finetune/config.json)
for 512 × 512 images in FP16, with 50 PNDM steps, guidance 7.5 and an empty
negative prompt. A seeded CPU generator supplies the initial noise.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the 553 original
prompts and seeds 42–594. It does not add `kurzgesagt style`.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kurzgesagt_style_finetune --full
```

The runner saves images and scores in
`outputs/kurzgesagt_style_finetune/geneval553_muxic500/`. Add `--score-only`
to reuse the generated images.
