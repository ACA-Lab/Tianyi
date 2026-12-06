# FLUX Logo Design

Logo Design is a LoRA for logos and typographic marks. It uses BF16 FLUX.1-dev at the author's 1024 × 1024 size, with 50 steps and guidance 3.5. Accept the FLUX.1-dev terms and set `HF_TOKEN` for the first download. [LoRA](https://huggingface.co/prithivMLmods/Logo-Design-Flux-LoRA/tree/307814a5744708c566eb4f66cee10f7a7a5ed7dc) · [Configuration](config.json)

```sh
bash tianyi/models/prithiv_flux_logo_design/run.sh \
    --prompt 'Logo Design, a blue and silver mountain badge for North Peak' \
    --seed 42 --output /outputs/logo.png
```

```sh
python3 evaluation/geneval/evaluate.py --model prithiv_flux_logo_design
```

The benchmark uses the first 100 GenEval prompts with CPU seeds 42–141. [GenEval protocol](../../../evaluation/geneval/README.md)
