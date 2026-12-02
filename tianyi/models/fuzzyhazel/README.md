# FuzzyHazel

The original A100 workflow first samples a 768 × 512 latent with 28 DPM++ 2M Karras steps. It resizes the latent to 1152 × 768 with nearest-exact interpolation, then samples it for 14 steps at denoise 0.6. Both passes use the requested seed and guidance scale 7. The workflow applies CLIP skip 2 and the released EasyNegative embedding. [Model release](https://huggingface.co/Lucetepolis/FuzzyHazel/tree/450a24bad773672b92943d805ac2c8e30a4684b6) · [EasyNegative embedding](https://huggingface.co/datasets/gsdf/EasyNegative/tree/60067b257337df8d7879142d870944fe4c6ab20d) · [ComfyUI workflow](workflow.json)

```bash
bash tianyi/models/fuzzyhazel/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fuzzyhazel/bench.png
```

Run the full 100-prompt evaluation from the repository root. The archived GenEval score was **0.61875**, with 71 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model fuzzyhazel
```
