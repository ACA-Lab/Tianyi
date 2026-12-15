# SD PixelArt SpriteSheet Generator on MetaX C500

This Stable Diffusion checkpoint generates pixel art sprite sheets with four views of a character. The author uses `PixelartLSS` as the prompt.

The first run downloads the [Diffusers weights](https://huggingface.co/Onodofthenorth/SD_PixelArt_SpriteSheet_Generator/tree/8229c9b6e928103f0e657cfe6b14d902cb2101d6)
from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/pixelart_spritesheet_generator/run.sh \
  --prompt 'PixelartLSS' --seed 42 \
  --output /outputs/pixelart_spritesheet_generator/example.png
```

The runner uses the [A100 settings](../../../models/pixelart_spritesheet_generator/config.json)
for 512 × 512 images in FP16, with 50 PNDM steps, guidance 7.5 and an empty
negative prompt. A seeded CPU generator supplies the initial noise.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the 553 original
prompts without adding the style word. Both platforms use seeds 42–594.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixelart_spritesheet_generator --full
```

The runner saves images and scores in
`outputs/pixelart_spritesheet_generator/geneval553_muxic500/`. Add `--score-only`
to reuse the generated images.
