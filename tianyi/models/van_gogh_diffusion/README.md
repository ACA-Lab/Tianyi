# Van Gogh Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/van_gogh_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/van_gogh_diffusion/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 25 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/dallinmackay/Van-Gogh-diffusion/tree/b02f2d853812d352e9d9023c2aae091878f1ee1e) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model van_gogh_diffusion
```

The archived results give 74/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.5875**. [GenEval protocol](../../../evaluation/geneval/README.md)
