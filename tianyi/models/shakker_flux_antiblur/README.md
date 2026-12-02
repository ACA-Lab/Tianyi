# Shakker FLUX AntiBlur

Generate an image with the AntiBlur LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The recorded generation used 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-AntiBlur/tree/e9177c0e3a2e5f7bad2971529ee5e7672581b463) · [Sampling parameters](config.json)

```sh
bash tianyi/models/shakker_flux_antiblur/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_antiblur/bench.png
```

The archived GenEval run used 100 prompts. The detector accepted 80/80 single-object and 19/20 two-object images, yielding mean category accuracy **0.975**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_antiblur
```
