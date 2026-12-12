# Genshin Landscape Diffusion on MLU590

[Genshin Landscape Diffusion](https://huggingface.co/Apocalypse-19/Genshin-Landscape-Diffusion/tree/74388a13f4c70119f2e44e8c9a30d090e658451b)
is a DreamBooth checkpoint for illustrated landscapes. Add the phrase
`ggenshin landscape` to a description of the scene.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/genshin_landscape_diffusion/config.json) sets
512 × 512 output, 50 DDIM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/genshin_landscape_diffusion/run.sh \
    --prompt 'a hillside village above a sunlit lake, ggenshin landscape' \
    --seed 42 --output /outputs/village.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model genshin_landscape_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
