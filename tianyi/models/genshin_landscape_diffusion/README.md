# Genshin Landscape Diffusion

[Genshin Landscape Diffusion](https://huggingface.co/Apocalypse-19/Genshin-Landscape-Diffusion/tree/74388a13f4c70119f2e44e8c9a30d090e658451b)
is a DreamBooth model for illustrated landscapes. The runner prefixes each
description with the author's trigger phrase, `ggenshin landscape`.

## Inference

```sh
bash tianyi/models/genshin_landscape_diffusion/run.sh \
    --prompt 'a hillside village above a sunlit lake' --seed 42 --output /outputs/village.png
```

The first run downloads the pinned checkpoint from Hugging Face. The CPU
encodes the text in FP16. The A100 denoises and decodes a 512 × 512 image
using [50 DDIM steps and guidance 7.5](config.json).

## Evaluation

```sh
python3 evaluation/geneval/evaluate.py --model genshin_landscape_diffusion
```

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The detector runs on CPU. Inference adds the trigger phrase to each prompt.
The detector checks the objects in the original prompt.
