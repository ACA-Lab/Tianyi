# UniDiffuser v1

The archived A100 benchmark used UniDiffuser’s text-to-image mode with a joint image–text diffusion model, CLIP text and image encoders, the GPT-2 text decoder and its VAE. It generated 512 × 512 images in FP16 with 50 third-order DPM-Solver++ steps, guidance scale 7.5 and a seeded CPU generator. [Model release](https://huggingface.co/thu-ml/unidiffuser-v1/tree/c70d4103763c0852ede8b83d9c5893e9846be7a2) · [Generation settings](config.json)

```bash
bash tianyi/models/unidiffuser_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/unidiffuser_v1/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.66875**, with 71 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model unidiffuser_v1
```
