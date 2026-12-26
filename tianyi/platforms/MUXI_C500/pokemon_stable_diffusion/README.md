# Pokémon Stable Diffusion on MetaX C500

Justin Pinkney fine-tuned Stable Diffusion to generate Pokémon characters from short descriptions.

The first run downloads the [Diffusers weights](https://huggingface.co/justinpinkney/pokemon-stable-diffusion/tree/811e00e56197502276d73ee1bc7e072b55a007e9)
from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/pokemon_stable_diffusion/run.sh \
  --prompt 'robotic cat with wings' --seed 42 \
  --output /outputs/pokemon_stable_diffusion/example.png
```

The runner uses the [A100 settings](../../../models/pokemon_stable_diffusion/config.json)
for 512 × 512 images in FP16, with 50 PNDM steps, guidance 7.5 and an empty
negative prompt. A seeded CPU generator supplies the initial noise.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the 553 original
prompts. Both platforms use seeds 42–594.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pokemon_stable_diffusion --full
```

The runner saves images and scores in
`outputs/pokemon_stable_diffusion/geneval553_muxic500/`. Add `--score-only`
to reuse the generated images.
