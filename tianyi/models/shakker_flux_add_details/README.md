# Shakker FLUX Add Details

Generate an image with the Add Details LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The recorded generation used 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-add-details/tree/dcc62e412091c3dd58533613f6e3801a77817680) · [Sampling parameters](config.json)

```sh
bash tianyi/models/shakker_flux_add_details/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_add_details/bench.png
```

The archived GenEval run used 100 prompts. The detector accepted 75/80 single-object and 17/20 two-object images, yielding mean category accuracy **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_add_details
```
