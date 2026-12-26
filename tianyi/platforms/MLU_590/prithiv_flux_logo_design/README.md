# FLUX Logo Design on MLU590

Logo Design is a LoRA for logos and typographic marks. It runs on the BF16 FLUX.1-dev checkpoint at 1024 × 1024, with 50 steps and guidance 3.5 on both platforms. Accept the FLUX.1-dev terms and set `HF_TOKEN` for the first download. [LoRA](https://huggingface.co/prithivMLmods/Logo-Design-Flux-LoRA/tree/307814a5744708c566eb4f66cee10f7a7a5ed7dc)

```sh
bash tianyi/platforms/MLU_590/prithiv_flux_logo_design/run.sh \
    --prompt 'Logo Design, a blue and silver mountain badge for North Peak' \
    --seed 42 --output /outputs/logo.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_logo_design
```

The benchmark uses the first 100 GenEval prompts and the same CPU seeds as A100. [GenEval protocol](../../../../evaluation/geneval/README.md)
