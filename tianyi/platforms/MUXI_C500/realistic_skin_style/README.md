# Realistic Skin Style on MetaX C500

Realistic Skin Style is a Stable Diffusion checkpoint for photorealistic
portraits. The runner downloads the
[public checkpoint](https://huggingface.co/shindi/realistic-skin-style/tree/cff2f9ef8f8a830697d4003e8eb570bea7985cc6)
from Hugging Face. Both platforms use FP16, 50 DDIM steps with
`v_prediction`, guidance 7.5, and a seeded CPU generator for 512 × 512 images.
The C500 text encoder processes two identical token rows for a single prompt
and returns the first result.

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. Run these commands from the repository root.

```bash
bash tianyi/platforms/MUXI_C500/realistic_skin_style/run.sh \
  --prompt 'A portrait of a woman in soft window light' --seed 42 \
  --output /outputs/realistic_skin_style/portrait.png
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_skin_style
```

The [GenEval evaluation](../../../../evaluation/geneval/README.md) scores
100 images for object presence and count.
