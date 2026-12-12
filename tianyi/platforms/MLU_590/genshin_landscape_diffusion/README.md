# Genshin Landscape Diffusion on MLU590

[Genshin Landscape Diffusion](https://huggingface.co/Apocalypse-19/Genshin-Landscape-Diffusion/tree/74388a13f4c70119f2e44e8c9a30d090e658451b)
is a DreamBooth model for illustrated landscapes. The runner adds
`ggenshin landscape` to the start of each prompt.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/genshin_landscape_diffusion/run.sh \
    --prompt 'a hillside village above a sunlit lake' --seed 42 --output /outputs/village.png
```

Both platforms use the [same settings](../../../models/genshin_landscape_diffusion/config.json).
The CPU encodes the text in FP16 and supplies the initial noise.
MLU590 runs the UNet and VAE in FP16, using 50 DDIM steps and guidance 7.5
for a 512 × 512 image.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model genshin_landscape_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) pairs the first 100 prompts
with seeds 42–141. The CPU detector uses the original object descriptions.
The final score averages the single-object and two-object accuracies.
