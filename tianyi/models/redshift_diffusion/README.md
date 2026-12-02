# Redshift Diffusion

The archived run used the published Diffusers UNet, VAE and CLIP encoder in FP16. It generated 512 × 512 images with 50 PNDM steps, guidance scale 7.5 and a CPU random generator. The GenEval prompts were used verbatim without the model card’s “redshift style” prefix. [Model release](https://huggingface.co/nitrosocke/redshift-diffusion/tree/80837fe18df05807861ab91c3bad3693c9342e4c) · [Generation settings](config.json)

```bash
bash tianyi/models/redshift_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/redshift_diffusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.65625**, with 77 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model redshift_diffusion
```
