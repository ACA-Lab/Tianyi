# Shakker FLUX AntiBlur

[AntiBlur](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-AntiBlur/tree/e9177c0e3a2e5f7bad2971529ee5e7672581b463) is a FLUX.1-dev LoRA for sharper photographs. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face. No trigger word is needed.

## Inference

The [author's settings](config.json) fuse the LoRA at scale 1.5. One A100 runs the BF16 pipeline at 768 × 1024 with 24 FlowMatch Euler steps and guidance 3.5.

```sh
bash tianyi/models/shakker_flux_antiblur/run.sh \
    --prompt 'a cyclist crossing a wet street at dusk' --seed 42 --output /outputs/antiblur.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) generates one image for each of the first 100 prompts using CPU seeds 42–141. It averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_antiblur
```
