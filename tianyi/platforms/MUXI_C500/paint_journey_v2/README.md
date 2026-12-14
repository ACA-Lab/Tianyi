# Paint Journey v2 on MetaX C500

Paint Journey v2 is a Stable Diffusion checkpoint for portraits and landscapes. Begin a prompt with `((oil painting))` for the oil paint effect.

The first run downloads the [Diffusers weights](https://huggingface.co/FredZhang7/paint-journey-v2/tree/267c3810ed59b61cde4db4f9a6fac78faec159f6)
from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/paint_journey_v2/run.sh \
  --prompt '((oil painting)) a boat on a lake at sunset' --seed 42 \
  --output /outputs/paint_journey_v2/example.png
```

The runner uses the [A100 settings](../../../models/paint_journey_v2/config.json)
for 512 × 512 images in FP16, with 50 PNDM steps, guidance 7.5 and an empty
negative prompt. A seeded CPU generator supplies the initial noise.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the 553 original
prompts without adding the style word. Both platforms use seeds 42–594.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model paint_journey_v2 --full
```

The runner saves images and scores in
`outputs/paint_journey_v2/geneval553_muxic500/`. Add `--score-only`
to reuse the generated images.
