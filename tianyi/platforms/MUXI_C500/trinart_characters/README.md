# TrinArt Characters 19.2M on MetaX C500

TrinArt Characters generates anime-style characters from text. The runner
downloads the [Diffusers checkpoint](https://huggingface.co/naclbit/trinart_characters_19.2m_stable_diffusion_v1/tree/8c75dc1b13814f23c5b42faee86dcd880767d26b)
from Hugging Face. Both platforms generate 512 × 512 images in FP16 with 50
PNDM steps, guidance 7.5, and a seeded CPU generator.

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. Run these commands from the repository root.

```bash
bash tianyi/platforms/MUXI_C500/trinart_characters/run.sh \
  --prompt 'an illustration of a musician holding a violin' --seed 42 \
  --output /outputs/trinart_characters/sample.png
```

For the full [GenEval benchmark](../../../../evaluation/geneval/README.md),
generate one image per prompt with seeds 42–594 and score all six categories.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model trinart_characters --full
```

Results are saved in `outputs/trinart_characters/geneval553_muxic500/`.
Add `--score-only` to score the same images again.
